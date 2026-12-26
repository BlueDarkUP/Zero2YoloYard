import os
import shutil
import subprocess
import sys
import time
import uuid

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import config
import database
import file_storage


def ffmpeg_bin():
    candidates = [
        os.path.join(PROJECT_ROOT, 'tools', 'ffmpeg-master-latest-win64-gpl-shared', 'bin', 'ffmpeg.exe'),
        shutil.which('ffmpeg'),
    ]
    for candidate in candidates:
        if candidate and os.path.exists(candidate):
            return candidate
    raise RuntimeError('ffmpeg executable not found')


def make_video(path, frames=120, fps=30, gop=15, width=160, height=90):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    duration = max(1.0, frames / float(fps))
    cmd = [
        ffmpeg_bin(), '-hide_banner', '-loglevel', 'error',
        '-f', 'lavfi', '-i', f'testsrc=size={width}x{height}:rate={fps}',
        '-t', f'{duration:.3f}', '-c:v', 'libx264', '-preset', 'ultrafast',
        '-g', str(gop), '-bf', '0', '-pix_fmt', 'yuv420p', '-y', path,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return path


def make_frame_images(root, count=3, width=128, height=96):
    import cv2
    import numpy as np
    os.makedirs(root, exist_ok=True)
    paths = []
    for i in range(count):
        p = os.path.join(root, f'f{i}.jpg')
        img = np.full((height, width, 3), (i * 37) % 255, dtype=np.uint8)
        cv2.rectangle(img, (10, 10), (60, 50), (255, 255, 255), 1)
        cv2.imwrite(p, img)
        paths.append(p)
    return paths


def unique_desc(prefix='z2yy_test'):
    return f'{prefix}_{uuid.uuid4().hex[:8]}'


def create_frame_project(description, frames=3, annotation_type='mixed', with_media=True):
    width, height = 128, 96
    images = make_frame_images(os.path.join(config.STORAGE_DIR, 'tmp_frames', uuid.uuid4().hex), frames, width, height)
    video_uuid = database.create_video_entry(
        description, 'frames.jpg', 0, int(time.time() * 1000),
        annotation_type=annotation_type, storage_mode='frames')
    for i, img in enumerate(images[:frames]):
        with open(img, 'rb') as fh:
            file_storage.save_frame_image(video_uuid, i, fh.read())
    database.bulk_insert_frame_rows(video_uuid, list(range(frames)))
    with database.engine.begin() as conn:
        from sqlalchemy import text
        conn.execute(text("""UPDATE videos SET status='READY', width=:w, height=:h, fps=30,
                             frame_count=:fc, extracted_frame_count=:fc, included_frame_count=:fc
                             WHERE video_uuid=:u"""),
                     {"w": width, "h": height, "fc": frames, "u": video_uuid})
    shutil.rmtree(os.path.dirname(images[0]), ignore_errors=True)
    return video_uuid


def create_indexed_project(description, frames=150, fps=30, gop=15):
    tmp = os.path.join(config.STORAGE_DIR, 'tmp_videos', f'{uuid.uuid4().hex}.mp4')
    make_video(tmp, frames=frames, fps=fps, gop=gop)
    video_uuid = database.create_video_entry(
        description, os.path.basename(tmp), os.path.getsize(tmp),
        int(time.time() * 1000), annotation_type='mixed', storage_mode='video')
    shutil.copy2(tmp, file_storage.get_video_path(video_uuid))
    os.remove(tmp)
    from video_index import get_video_index_service
    get_video_index_service().finalize_indexed_video(video_uuid)
    return video_uuid


def sample_annotations(classifications=None):
    from annotation_model import AnnotationData, AnnotationObject, ellipse_from_points
    return AnnotationData(
        objects=[
            AnnotationObject(id='box_1', type='bbox', label='car', bbox=[10, 12, 60, 50],
                             attributes={'ocr_text': 'ABC-123', 'color': 'red'},
                             z_order=2, occluded=True),
            AnnotationObject(id='poly_1', type='polygon', label='road',
                             points=[[5, 5], [40, 5], [40, 30]], z_order=0),
            AnnotationObject(id='line_1', type='polyline', label='lane',
                             points=[[2, 60], [30, 55], [60, 62]], z_order=1),
            AnnotationObject(id='pts_1', type='points', label='defect',
                             points=[[8, 9], [18, 19], [28, 29]], z_order=3),
            AnnotationObject(id='ell_1', type='ellipse', label='sign',
                             ellipse=ellipse_from_points(80, 40, 10, 5, 25), z_order=4),
            AnnotationObject(id='cub_1', type='cuboid', label='truck',
                             points=[[70, 10], [90, 10], [90, 30], [70, 30],
                                     [72, 6], [92, 6], [92, 26], [72, 26]], z_order=5),
        ],
        classifications=classifications or ['day'],
    )


def ensure_test_user_ready(*usernames):
    """Clear must_change_password flag for automated test accounts (non-password-policy suites)."""
    target_names = usernames or ('admin', 'reviewer', 'annotator')
    from sqlalchemy import text
    with database.engine.begin() as conn:
        for uname in target_names:
            conn.execute(
                text("UPDATE users SET must_change_password = 0 WHERE username = :u"),
                {"u": uname}
            )


def cleanup_video(video_uuid):
    if not video_uuid:
        return
    try:
        database.delete_video(video_uuid)
    finally:
        file_storage.delete_video_files(video_uuid)


def cleanup_description(prefix):
    for v in database.get_all_video_list():
        if (v.get('description') or '').startswith(prefix):
            cleanup_video(v['video_uuid'])


def cleanup_datasets(prefix):
    for dataset in database.get_dataset_list():
        if (dataset.get('description') or '').startswith(prefix):
            database.delete_dataset(dataset['dataset_uuid'])
            file_storage.delete_dataset_files(dataset['dataset_uuid'])
