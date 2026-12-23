# SPDX-FileCopyrightText: 2026 Harri Kaimio
# SPDX-License-Identifier: Apache-2.0
"""Capture-wide native wand analysis with fail-closed atomic publication.

Workers own decoders and marker caches. Only the parent compiles and publishes a
complete diagnostic bundle; this module has no database or selection authority.
"""
from dataclasses import asdict
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import tempfile
import threading
import time

import av

from .decoder_configuration import DecoderConfiguration, opencv_thread_budget
from .native_source import source_hash
from .quick_wand import NotQuick, QuickFrames, analyze_quick_wand_video, led_check
from .video_index import PassRecorder
from .reusable_wand import NativeWandFrames, NativeWandMarkers, analyze_reusable_wand_video, _decoder_api, decoder_identity

# Held while a worker starts with a changed environment: several threads may each analyse a camera.
_ENVIRONMENT = threading.Lock()
PRODUCER = 'posetrak.pyav-native-order.v1'

# Memory of one worker: an interpreter with NumPy, OpenCV and PyAV, plus the pictures the decoder
# and the analysis hold at once. Six 7-8 min 4K HEVC files measured 0.55-0.65 GiB a worker, the
# same for a 60 s and a 7 min file: nothing grows with the length. The picture count is about
# twice what that measurement implies, for codecs that keep more reference pictures.
WORKER_BASE_BYTES = 400 * 2**20
PICTURES_IN_FLIGHT = 16
# Share of the free memory an analysis may plan to use; the rest is for the other programs.
MEMORY_SHARE = 0.8


def worker_memory_bytes(width, height):
    """Planned peak memory of one worker decoding a *width* x *height* video."""
    return WORKER_BASE_BYTES + PICTURES_IN_FLIGHT * width * height * 3


def workers_for_memory(sizes, available, wanted=3):
    """How many workers, up to *wanted*, fit in *available* bytes for videos of these
    ``(width, height)`` sizes; 0 when not even one does. Any worker may get the largest."""
    need = max(worker_memory_bytes(w, h) for w, h in sizes)
    return max(0, min(wanted, len(sizes), int(available * MEMORY_SHARE // need)))


def authenticate(path, expected, cancelled=lambda: False):
    before = Path(path).stat()
    digest = source_hash(path, cancelled, expected)
    after = Path(path).stat()
    identity = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
    if digest != expected or identity(before) != identity(after):
        raise ValueError('Wand source changed during analysis')
    return identity(after)


class AuthenticatedFrames:
    """Authenticate before and after every complete or early-closed native pass."""
    def __init__(self, frames, path, sha256, cancelled):
        self.frames, self.path, self.sha256, self.cancelled = frames, path, sha256, cancelled

    def __call__(self, video):
        before = authenticate(self.path, self.sha256, self.cancelled)
        iterator = iter(self.frames(video))
        try:
            yield from iterator
        finally:
            iterator.close()
            after = authenticate(self.path, self.sha256, self.cancelled)
            if before != after:
                raise ValueError('Wand source replaced between native passes')


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def pausable(cancelled, pause):
    """A cancellation check that also holds its caller while *pause* is set.

    The analysis asks it between frames and between stages, so it stops working there and goes on
    from the same place. A cancellation, or the end of the parent process, ends the wait.

    Args:
        cancelled: The check, returning whether to stop.
        pause: An event with ``is_set``; None never pauses.

    Returns:
        *cancelled*, waiting first while paused.
    """
    if pause is None:
        return cancelled

    def check():
        while pause.is_set() and not cancelled():
            time.sleep(0.1)
        return cancelled()

    return check


def _worker(task, event, messages):
    started = time.monotonic()
    parent = mp.parent_process()
    cancelled = pausable(lambda: event.is_set() or (parent is not None and not parent.is_alive()), task['pause'])
    try:
        import av
        import numpy as np
        config = DecoderConfiguration(**task['configuration'])
        video, target = task['video'], task['target']
        folder = Path(task['folder']); folder.mkdir()
        def progress(value):
            messages.put(('progress', task['index'], value))
        quick = task['options'].get('quick', False)
        def decoded(video_id, done, expected):
            progress(dict(stage='decode', video_id=video_id, frames_done=done, frames_expected=expected,
                          percent=min(100, 100*done//expected) if expected else None, passes=1 if quick else 2))
        recorder = PassRecorder() if task['frame_index'] else None
        frames = NativeWandFrames({video['video_id']: task['path']}, decoder_config=config, cancelled=cancelled,
                                  recorder=recorder, on_progress=decoded)
        guarded = AuthenticatedFrames(frames, task['path'], video['source_sha256'], cancelled)
        markers = NativeWandMarkers(target['dictionary'], video['video_id'], video['source_sha256'])
        cache = Path(task['cache']) if task['cache'] else None
        if cache and cache.exists():
            markers.load(cache)
        with opencv_thread_budget(config):
            if quick:
                before = authenticate(task['path'], video['source_sha256'], cancelled)
                frames = QuickFrames(task['path'], video['video_id'], video['source_sha256'], decoder_config=config,
                                     cancelled=cancelled, on_progress=decoded)
                analysis = analyze_quick_wand_video(video, target, frames, markers, options=task['options'],
                                                    cancelled=cancelled, progress=progress, moment=task['moment'])
                if authenticate(task['path'], video['source_sha256'], cancelled) != before:
                    raise ValueError('Wand source replaced during the analysis')
            else:
                analysis = analyze_reusable_wand_video(video, target, guarded, markers,
                    options=task['options'], cancelled=cancelled, progress=progress,
                    first_pass_dir=task['first_pass_dir'], clear_of=task['clear_of'])
            if target.get('static') and analysis.result['status'] != 'fine_decoded':
                try:
                    reader = frames if quick else QuickFrames(
                        task['path'], video['video_id'], video['source_sha256'], decoder_config=config,
                        cancelled=cancelled)
                    analysis.result['led_check'] = led_check(reader, video, target, task['options'])
                except (NotQuick, ValueError, av.FFmpegError) as error:  # it only explains the result
                    progress(dict(stage='led_check', video_id=video['video_id'], message=str(error)))
        if cancelled():
            raise InterruptedError('Wand worker cancelled')
        if recorder is not None:
            # Every pass was authenticated against this hash before and after it.
            recorder.save(task['frame_index'], video['source_sha256'])
        np.savez_compressed(folder/'index.npz',
            ordinals=np.array([r.ordinal for r in analysis.native_index]),
            pts=np.array([r.pts for r in analysis.native_index]),
            domains=np.array([r.pts_segment for r in analysis.native_index]),
            time_base_numerators=np.array([r.time_base.numerator for r in analysis.native_index]),
            time_base_denominators=np.array([r.time_base.denominator for r in analysis.native_index]))
        np.savez_compressed(folder/'traces.npz', **analysis.traces)
        np.savez_compressed(folder/'evidence.npz', **analysis.evidence)
        analysis.result['file_producer'] = dict(name=PRODUCER, pyav=av.__version__, image_transform='native-v1')
        analysis.result['file_metrics'] = dict(frames.metrics, marker_detections=markers.calls,
            full_frame_detections=markers.full_calls, roi_detections=markers.roi_calls)
        _write_json(folder/'video.json', analysis.result)
        if cache:
            markers.save(cache)
        messages.put(('done', task['index'], dict(detector_fingerprint=markers.fingerprint,
            wall_s=time.monotonic()-started)))
    except BaseException as error:
        event.set()
        messages.put(('failed', task['index'], dict(error=type(error).__name__, message=str(error))))
        raise


def _run_workers(tasks, workers, cancelled, progress, target=_worker):
    """Bound processes, each running *target*, and stop even a numerically busy sibling after failure."""
    context = mp.get_context('spawn'); event = context.Event(); messages = context.Queue()
    running = {}; outcomes = {}; pending = iter(tasks); exited = {}
    def start():
        task = next(pending, None)
        if task is not None:
            process = context.Process(target=target, args=(task,event,messages), daemon=True)  # ends with the program
            # Spawned interpreters import NumPy before entering the worker. Bound
            # BLAS/OpenMP pools in their inherited environment, then restore ours.
            names = ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')
            with _ENVIRONMENT:
                previous = {name:os.environ.get(name) for name in names}
                try:
                    for name in names: os.environ[name] = '1'
                    process.start()
                finally:
                    for name,value in previous.items():
                        if value is None: os.environ.pop(name,None)
                        else: os.environ[name] = value
            running[task['index']] = process
    try:
        for _ in range(min(workers,len(tasks))): start()
        while running:
            if cancelled():
                raise InterruptedError('Wand capture cancelled')
            try:
                kind, index, value = messages.get(timeout=.05)
            except queue.Empty:
                for index, process in running.items():
                    if process.exitcode is not None:
                        # A worker may exit before its queue feeder finishes. A
                        # clean exit is checked after pending messages are read.
                        exited.setdefault(index,time.monotonic())
                        if process.exitcode != 0 or time.monotonic()-exited[index]>2:
                            raise RuntimeError(f'Wand worker {index} exited ({process.exitcode})')
                continue
            if kind == 'progress':
                progress(dict(value, worker=index))
            elif kind == 'failed':
                raise RuntimeError(f"Wand worker {index}: {value['error']}: {value['message']}")
            elif kind == 'done':
                process = running.pop(index);process.join()
                if process.exitcode != 0:
                    raise RuntimeError(f'Wand worker {index} failed after completion')
                outcomes[index] = value;start()
        return outcomes
    finally:
        event.set()
        # Cooperative readers close first; bounded force-stop covers synchronous fits.
        deadline = time.monotonic()+2
        for process in running.values(): process.join(max(0,deadline-time.monotonic()))
        for process in running.values():
            if process.is_alive(): process.terminate()
        for process in running.values(): process.join()
        messages.close()


def analyze_reusable_wand_capture(request, *, sources, output, capture_id, workers=3,
                                  resource_cap=None, cache=None, cancelled=lambda: False,
                                  progress=lambda event: None, first_pass_dir=None,
                                  frame_index_dir=None, pause=None, moment=None, clear_of=()):
    """Authenticate finalized host sources and publish one diagnostic-only directory.

    `sources` binds each video to its hash, camera/chapter, mode and intrinsics.
    Partial directories are diagnostic scratch only; their names are never a
    publication. Existing destinations and selected configurations are untouched.
    ``first_pass_dir`` holds reusable first passes; no result depends on it.
    ``frame_index_dir`` is an existing directory, outside the bundle, that receives
    ``video-NNN.npz`` (NNN the video's position in the request) for each video one of
    whose passes read the whole file; ``posetrak.analysis.video_index.publish_pass``
    stores it as the video's index. Progress events of stage ``decode`` carry
    ``frames_done``, ``frames_expected`` and ``percent`` (None if unknown).
    ``pause`` is a multiprocessing event that holds the workers between frames while it is set.
    ``moment`` is the shared check moment of quick analyses
    (:func:`~posetrak.analysis.quick_wand.analyze_quick_wand_video`); ``clear_of`` lists (start, end) in file
    seconds in which a whole analysis should check its clock, not fit it, because cameras timed quickly are
    compared there.
    """
    started = time.monotonic();decoder,models,contract = _decoder_api()
    from posetrak.sync.from_wand_analysis import compile_wand_candidate
    if type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError('One to four wand workers required')
    budget = min(24,os.process_cpu_count() or 1)
    resource_cap = budget if resource_cap is None else resource_cap
    if type(resource_cap) is not int or not workers <= resource_cap <= budget:
        raise ValueError('Wand workers exceed aggregate machine resource budget')
    per_worker = resource_cap//workers
    configuration = DecoderConfiguration('FRAME', min(6,max(1,per_worker-1)),1,per_worker)
    request = json.loads(json.dumps(request));sources = json.loads(json.dumps(sources))
    if request.get('schema') != 'sync-device.wand-decode-request.v1':
        raise ValueError('Unsupported wand capture request')
    target = models.WandTarget.from_dict(request['target']);options = models.DecodeOptions(**request.get('options',{}))
    videos = request['videos'];ids = [v['video_id'] for v in videos]
    if not ids or len(set(ids)) != len(ids) or set(ids) != set(sources):
        raise ValueError('Distinct complete host source bindings required')
    paths = [Path(v['path']).resolve() for v in videos]
    if len(set(paths)) != len(paths):
        raise ValueError('Distinct source files required')
    chapters = {}
    for video in videos:
        source = sources[video['video_id']]
        if any(source.get(k) != video.get(k,0) for k in ('camera_id','chapter_index')) or models.CameraModel.from_dict(source['camera_model']) != models.CameraModel.from_dict(video['camera_model']):
            raise ValueError('Host source camera/chapter/calibration mismatch')
        if not source.get('mode_id') or not source.get('mode'):
            raise ValueError('Explicit host camera mode required')
        chapters.setdefault(video['camera_id'],[]).append(video.get('chapter_index',0))
    if any(indices != list(range(len(indices))) for indices in chapters.values()):
        raise ValueError('Ordered complete chapters required')
    output = Path(output).resolve()
    if output.exists(): raise FileExistsError(output)
    if cancelled(): raise InterruptedError('Wand capture cancelled')
    for video,path in zip(videos,paths): authenticate(path,sources[video['video_id']]['sha256'],cancelled)
    authentication_s=time.monotonic()-started
    output.parent.mkdir(parents=True,exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.'+output.name+'-partial-',dir=output.parent))
    try:
        tasks=[]
        for i,(video,path) in enumerate(zip(videos,paths)):
            sha=sources[video['video_id']]['sha256']
            key=contract.fingerprint(dict(source=sha,video=video['video_id'],dictionary=target.dictionary))
            tasks.append(dict(index=i,video=dict(video,source_sha256=sha),path=str(path),target=target.to_dict(),
                options=options.to_dict(),folder=str(stage/f'video-{i:03}'),configuration=asdict(configuration),
                cache=str(Path(cache)/f'{key}.json') if cache else None,
                first_pass_dir=str(first_pass_dir) if first_pass_dir else None,
                frame_index=str(Path(frame_index_dir)/f'video-{i:03}.npz') if frame_index_dir else None,
                pause=pause,moment=moment,clear_of=list(clear_of)))
        worker_start=time.monotonic()
        outcomes=_run_workers(tasks,workers,cancelled,progress)
        workers_s=time.monotonic()-worker_start
        assembly_start=time.monotonic()
        if cancelled():raise InterruptedError('Wand capture cancelled')
        fingerprints={v['detector_fingerprint'] for v in outcomes.values()}
        if len(fingerprints)!=1: raise ValueError('Wand detector policies differ')
        analyses=[];indexes={};evidence={}
        import numpy as np
        for i,video in enumerate(videos):
            folder=stage/f'video-{i:03}';vid=video['video_id']
            analyses.append(decoder.VideoAnalysis(json.loads((folder/'video.json').read_text()),{},{}))
            for name,mapping in [('index',indexes),('evidence',evidence)]:
                with np.load(folder/(name+'.npz'),allow_pickle=False) as arrays:
                    mapping[vid]={k:arrays[k] for k in arrays.files}
        result=decoder.assemble_result(analyses,target,emission_group_id=request['emission_group_id'],
            run_id=request.get('run_id'),options=options,detector_fingerprint=next(iter(fingerprints)))
        result=json.loads(json.dumps(result,allow_nan=False))
        result['request_sha256']=contract.fingerprint(request)
        result['host_execution']=dict(producer=PRODUCER,workers=workers,configuration=configuration.audit(),
            aggregate_resource_cap=resource_cap)
        result['decoder']=decoder_identity(decoder)
        from sync_device.wand_report import write_diagnostics
        write_diagnostics(stage,result)
        candidate=compile_wand_candidate(request,result,sources=sources,indexes=indexes,evidence=evidence,capture_id=capture_id)
        for video,path in zip(videos,paths): authenticate(path,sources[video['video_id']]['sha256'],cancelled)
        performance=dict(wall_s=time.monotonic()-started,authentication_s=authentication_s,workers_s=workers_s,assembly_authentication_s=time.monotonic()-assembly_start,workers=outcomes)
        _write_json(stage/'request.json',request);_write_json(stage/'sources.json',sources)
        _write_json(stage/'performance.json',performance)
        _write_json(stage/'result.json',result);_write_json(stage/'candidate.json',candidate)
        if cancelled(): raise InterruptedError('Wand capture cancelled before publication')
        stage.rename(output)
        return candidate
    except BaseException as error:
        # Never leave an assembled result or candidate even in failed scratch.
        for name in ('result.json','candidate.json'):
            (stage/name).unlink(missing_ok=True)
        _write_json(stage/'failure.json',dict(complete=False,error=type(error).__name__,message=str(error)))
        raise


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request',type=Path,required=True);parser.add_argument('--sources',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--capture-id',required=True)
    parser.add_argument('--cache',type=Path);parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--resource-cap',type=int)
    args=parser.parse_args()
    request=json.loads(args.request.read_text(encoding='utf-8'))
    for video in request['videos']: video['path']=str((args.request.parent/video['path']).resolve())
    analyze_reusable_wand_capture(request,sources=json.loads(args.sources.read_text(encoding='utf-8')),
        output=args.output,capture_id=args.capture_id,cache=args.cache,workers=args.workers,resource_cap=args.resource_cap,
        progress=lambda e:print(json.dumps(e),flush=True))

if __name__=='__main__':main()
