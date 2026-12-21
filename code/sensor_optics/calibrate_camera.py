"""LeTouch 单目标定。使用 A4 模板中的任意一块，整组照片的板和焦距保持不变。

python3 code/sensor_optics/calibrate_camera.py capture --device 0 --width 800 --height 480
python3 code/sensor_optics/calibrate_camera.py fit --square-mm 3
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

if __package__:
    from .camera_model import Camera
else:
    from camera_model import Camera

PATTERN = (9, 6)  # inner corners
CALIBRATION_DIR = Path(__file__).resolve().parent / 'calibration'


def detect(gray):
    ok, corners = cv2.findChessboardCornersSB(gray, PATTERN, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        ok, corners = cv2.findChessboardCorners(gray, PATTERN)
    if not ok:
        return None
    # Limit the refinement window for small or inclined boards.
    grid = corners.reshape(PATTERN[1], PATTERN[0], 2)
    pitch = min(np.linalg.norm(np.diff(grid, axis=i), axis=2).min() for i in (0, 1))
    window = min(5, int(pitch * .32))
    if window >= 2:
        cv2.cornerSubPix(gray, corners, (window, window), (-1, -1),
                         (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, .001))
    return corners


def capture(args):
    folder = args.images
    folder.mkdir(parents=True, exist_ok=True)
    device = int(args.device) if args.device.isdecimal() else args.device
    cap = cv2.VideoCapture(device)
    if not cap.isOpened():
        raise ValueError('无法打开摄像头，请检查 --device 和设备占用状态')
    try:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        print('识别完整棋盘后按空格保存原图，Q 或 Esc 退出。请保持焦距和采集模式不变。')
        count = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                raise ValueError('读取摄像头失败')
            h, w = frame.shape[:2]
            if (w, h) != (args.width, args.height):
                raise ValueError(f'实际分辨率 {w}x{h} 与请求不符。请确认设备模式，按实际宽高重新运行。')
            corners = detect(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            view = frame.copy()
            if corners is not None:
                cv2.drawChessboardCorners(view, PATTERN, corners, True)
            status = 'SPACE to save' if corners is not None else 'Show all 9x6 corners'
            cv2.putText(view, f'{w}x{h}  {count} saved  {status}  Q quit', (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 230, 255), 2)
            cv2.imshow('LeTouch calibration', view)
            key = cv2.waitKey(10) & 255
            if key in (27, ord('q'), ord('Q')):
                break
            if key == 32 and corners is not None:
                index = count
                path = folder / f'board_{index:04}.png'
                while path.exists():
                    index += 1
                    path = folder / f'board_{index:04}.png'
                if not cv2.imwrite(str(path), frame):
                    raise OSError(f'无法保存 {path}')
                count += 1
                print('已保存', path)
    finally:
        cap.release()
        cv2.destroyAllWindows()


def read_views(folder):
    views, size = {}, None
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'):
            continue
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
        if gray is None:
            print('跳过无法读取的文件', path.name)
            continue
        if size is not None and size != gray.shape[::-1]:
            raise ValueError(f'{path.name} 尺寸不一致，请分开标定不同分辨率')
        size = gray.shape[::-1]
        corners = detect(gray)
        if corners is None:
            print('未检测到完整棋盘，跳过', path.name)
        else:
            views[path.name] = corners.reshape(-1, 2).astype(float)
    if len(views) < 12:
        raise ValueError(f'仅识别到 {len(views)} 张，脚本至少需要 12 张，建议 25 至 40 张')
    print(f'识别到 {len(views)} 张，图像尺寸 {size}')
    return size, views


def estimate(model, obj, views, size):
    images = [p.reshape(-1, 1, 2) for p in views]
    if model == 'fisheye':
        flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
        rms, K, D, rotations, translations = cv2.fisheye.calibrate(
            [obj[:, None, :].copy() for _ in images], images, size, None, None, flags=flags,
            criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 150, 1e-8))
    else:
        rms, K, D, rotations, translations = cv2.calibrateCamera(
            [obj.astype(np.float32)]*len(images), [p.astype(np.float32) for p in images],
            size, None, None)
    if not np.isfinite(rms):
        raise ValueError('求解未收敛')
    camera = Camera(model, size, K, D)
    errors = [point_rms(residual(np.r_[r.ravel(), t.ravel()], camera, obj, p))
              for r, t, p in zip(rotations, translations, views)]
    return camera, rms, errors


def residual(pose, camera, obj, pixels):
    xyz = obj @ cv2.Rodrigues(pose[:3])[0].T + pose[3:]
    return (camera.project(xyz[:, :2]/xyz[:, 2:]) - pixels).ravel()


def point_rms(diff):
    return float(np.sqrt(np.mean(np.sum(diff.reshape(-1, 2)**2, axis=1))))


def validation_rms(camera, obj, pixels):
    # Intrinsics stay fixed. Estimate only the board pose in the held-out image.
    ok, r, t = cv2.solvePnP(obj, camera.unproject(pixels), np.eye(3), None)
    if not ok:
        raise ValueError('无法确定验证图中的标定板姿态')
    fit = least_squares(residual, np.r_[r.ravel(), t.ravel()], args=(camera, obj, pixels))
    if not fit.success:
        raise ValueError('验证图的位姿求解未收敛')
    return point_rms(fit.fun)


def evaluate(model, obj, views, size):
    train = [p for i, p in enumerate(views.values()) if i % 5 != 4]
    train_camera, _, _ = estimate(model, obj, train, size)
    tests = {name: validation_rms(train_camera, obj, p)
             for i, (name, p) in enumerate(views.items()) if i % 5 == 4}
    score = float(np.sqrt(np.mean(np.square(list(tests.values())))))
    camera, rms, errors = estimate(model, obj, list(views.values()), size)
    fov = camera.fov()
    if not np.isfinite([score, *errors, *fov.values()]).all():
        raise ValueError('标定结果含无效数字')
    return dict(model=model, K=camera.K.tolist(), D=camera.D.tolist(), fov_deg=fov,
                coefficient_order=('k1 k2 k3 k4' if model == 'fisheye' else 'k1 k2 p1 p2 k3'),
                rms_px=rms, per_image_rms_px=dict(zip(views, errors)),
                validation_rms_px=score, validation_images_px=tests,
                training_fov_deg=train_camera.fov())


def fit(args):
    if not np.isfinite(args.square_mm) or args.square_mm <= 0:
        raise ValueError('格距必须为正数')
    if args.images.resolve() == args.output.parent.resolve():
        raise ValueError('输出目录应与原始照片目录分开，以免将覆盖图当作标定照片')
    size, views = read_views(args.images)
    obj = np.zeros((np.prod(PATTERN), 3), dtype=float)
    obj[:, :2] = np.indices(PATTERN).T.reshape(-1, 2) * args.square_mm
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    coverage = np.zeros((*size[::-1], 3), np.uint8)
    for p in views.values():
        for x, y in np.rint(p).astype(int):
            cv2.circle(coverage, (x, y), 2, (80, 210, 160), -1)
    if not cv2.imwrite(str(out.with_name(out.stem+'_coverage.png')), coverage):
        raise OSError('无法保存角点分布图')
    candidates = []
    for model in (['fisheye', 'pinhole'] if args.model == 'auto' else [args.model]):
        try:
            result = evaluate(model, obj, views, size)
        except (cv2.error, ValueError, RuntimeError) as exc:
            print(f'{model} 跳过，{exc}')
            continue
        candidates.append(result)
        print(f"{model} 全部图像 RMS {result['rms_px']:.3f} px，留出验证 RMS "
              f"{result['validation_rms_px']:.3f} px，视场角 {result['fov_deg']}")
    if not candidates:
        raise ValueError('无可用模型。请检查清晰度、姿态变化和四角覆盖，补拍后重试。')
    best = min(candidates, key=lambda m: m['validation_rms_px'])
    notes = []
    # These are practical prompts for recapture, not universal pass/fail limits.
    norm = (np.concatenate(list(views.values()))+.5)/size
    if any(not np.any(np.all(np.abs(norm-c) < .18, axis=1)) for c in np.ndindex(2, 2)):
        notes.append('角点未充分覆盖四角，对角视场角包含较多外推，请检查覆盖图并补拍。')
    worst = max(best['per_image_rms_px'], key=best['per_image_rms_px'].get)
    if best['per_image_rms_px'][worst] > 1:
        notes.append(f'单张误差最大的是 {worst}，超过 1 px，请检查该照片。')
    if best['validation_rms_px'] > .5:
        notes.append('验证误差超过 0.5 px，请排查模糊、反光、翘曲或对焦变化。')
    if max(abs(v-best['training_fov_deg'][k]) for k, v in best['fov_deg'].items()) > 2:
        notes.append('留出部分照片后视场角变化超过 2°，建议补拍并复测。')
    if len(candidates) == 2 and abs(candidates[0]['fov_deg']['diagonal'] -
                                    candidates[1]['fov_deg']['diagonal']) > 3:
        notes.append('两种模型的对角视场角相差超过 3°，建议补拍边缘并独立复测。')
    report = dict(best, image_size=size, square_mm=args.square_mm, inner_corners=PATTERN,
                  warnings=notes, opencv_version=cv2.__version__,
                  comparison={c['model']: {k: c[k] for k in ('validation_rms_px', 'fov_deg')}
                              for c in candidates})
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    print(f"已保存 {out}，选用 {best['model']}\nK = {np.array(best['K'])}\nD = {best['D']}")
    for note in notes:
        print('提示:', note)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    cap = sub.add_parser('capture', help='从摄像头保存原始棋盘图')
    cap.add_argument('--device', default='0')
    cap.add_argument('--width', type=int, default=800)
    cap.add_argument('--height', type=int, default=480)
    cal = sub.add_parser('fit', help='标定相机并保存 JSON 和角点分布图')
    for cmd in (cap, cal):
        cmd.add_argument('--images', type=Path, default=CALIBRATION_DIR / 'images')
    cal.add_argument('--square-mm', type=float, required=True, help='单格边长，单位 mm')
    cal.add_argument('--model', choices=['auto', 'pinhole', 'fisheye'], default='auto')
    cal.add_argument('--output', type=Path, default=CALIBRATION_DIR / 'camera.json')
    args = parser.parse_args()
    try:
        (capture if args.command == 'capture' else fit)(args)
    except (OSError, ValueError, cv2.error) as exc:
        parser.exit(1, f'错误: {exc}\n')


if __name__ == '__main__':
    main()
