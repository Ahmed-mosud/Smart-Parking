# -*- coding: utf-8 -*-
"""Smart Parking Occupancy Detection | Team of seven

دليل الكود
افتح الملف في VS Code. استخدم Ctrl+G لرقم أول سطر أو Ctrl+F لعلامة القسم.
كل قسم له بداية ونهاية. ممكن تطوي باقي الأقسام من السهم جنب العنوان.
الأرقام لتوزيع الشرح والمراجعة، والتشغيل بيستخدم نفس الكود لكل التيم.

  1      146 -  429     الليدر | دمج المشروع و HOG + SVM
  2      432 -  556     الداتا | PKLot وتقسيم الأيام وفحص الصور
  3      559 -  828     المعالجة | تجهيز الصور و Augmentation وقياس السرعة
  4      831 - 1191     الركنات | خرائط الكاميرات والمطابقة والعد وتحليل الأخطاء
  5    1194 - 1357     التعلم العميق | CNN و MobileNetV2
  6    1360 - 1694     كشف المركبات | YOLOv8n وتجهيز العرض
  7    1697 - 2083     التقييم | الدقة و F1 ومراجعة النتائج
  UI   2086 - 2722      الواجهة المشتركة والتنسيق مع الليدر

مسار الصورة من أول الضغط على Analyze
  Viewer.start -> analyze_frame -> recognize -> assess -> Viewer.render -> draw
  scan -> match                كشف المركبات ثم ربطها بالركنات
  crop_slot -> probabilities   قص الركنات ثم تصنيفها

للتشغيل من مجلد المشروع
  python Smart_Parking_Team.py
  python Smart_Parking_Team.py --team
  python Smart_Parking_Team.py --member 4
  python Smart_Parking_Team.py --help

الكود كله هنا. الصور والأوزان وملفات الخرائط والتقارير محفوظة كمصادر خارجية بجوار الملف.
القراءة والفهرس متاحين من غير المكتبات. تدريب الموديلات من جديد يحتاج أرشيف التدريب.
"""

import argparse
import base64
import collections
import copy
import csv
import glob
import hashlib
import json
import os
import platform
import statistics
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

# Shared navigation. It works even without OpenCV, Tk or trained models.
def team_index(member=None):
    """Read the section markers directly so line numbers follow future edits."""
    lines = Path(__file__).read_text(encoding="utf-8-sig").splitlines()
    marker = "# region " + "MEMBER" + "_"
    for i, line in enumerate(lines):
        if line.startswith('# region SHARED' + '_UI') and member in (None, 1):
            print(f'\nShared UI   [line {i+1}]')
        if not line.startswith(marker):
            continue
        number = int(line[len(marker):].split()[0])
        if member is not None and number != member:
            continue
        stop = next(j for j in range(i + 1, len(lines)) if lines[j].startswith("# endregion"))
        print(f"\n{line[len('# region '):]}   [{i+1}-{stop+1}]")
        if member:
            for j in range(i + 1, stop):
                if j < i + 4 or lines[j].startswith("# --- "):
                    print(f"{j+1:4}   {lines[j].lstrip('# ')}")
                elif lines[j].startswith(("def ", "class ")):
                    print(f"{j+1:4}       {lines[j].split('(')[0].rstrip(':')}")


def usage():
    print("""Smart Parking | python Smart_Parking_Team.py [command] [options]

  --team | --member 1..7   Show section line numbers and presentation notes
  gui | --check            Open the live viewer or run its hidden smoke test
  photo IMAGE [--map MAP] [--out RESULT.png]   Analyze a new photo
  audit                    Check the day split and all gallery files
  evaluate                 Score saved decisions using the bundled labels
  benchmark --images data/own_samples --slots auto --runs 1
  classic [--check]        Compare single models in the earlier viewer
  classic-photo --image IMAGE --model cnn32 [--original] [--out FILE]
  gallery-build            Recompute and save predictions for all bundled photos
  gallery-html [--preview FILE.html]    Generate the offline gallery
  classic-build | classic-html          Rebuild the comparison gallery
  check-extension | review-html         Separate visual review of added spaces
  compare                  Compare the saved original validation runs

Commands below need the separate team training data. Use a working copy,
because training replaces checkpoints and evaluation rewrites reports.
  regroup ORIGINAL_ZIP
  train-hog --root TRAIN_FOLDER
  augment REGROUPED_ZIP
  train-cnn REGROUPED_ZIP
  train-mobile REGROUPED_ZIP
  test-original REGROUPED_ZIP
  score-yolo REGROUPED_ZIP
  audit-crops REGROUPED_ZIP""")


if __name__ == "__main__":
    if sys.argv[1:2] in (["--team"], ["--member"]):
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        if sys.argv[1] == "--member":
            if len(sys.argv) != 3 or sys.argv[2] not in list("1234567"):
                raise SystemExit("Use --member followed by a number from 1 to 7.")
            team_index(int(sys.argv[2]))
        else:
            team_index()
        raise SystemExit(0)
    if sys.argv[1:2] in (["-h"], ["--help"]):
        usage()
        raise SystemExit(0)

HERE = Path(__file__).resolve().parent
ROOT = next((p for p in (HERE, HERE / "Project", Path.cwd(), Path.cwd() / "Project")
             if (p / "slots/wide").is_dir() and (p / "models").is_dir()), HERE)
PHOTOS = ROOT / "data"
LAYOUTS = ROOT / "slots/wide"
KEYS = ["pucpr", "ufpr04_test", "ufpr04", "ufpr05", "pucpr_crop", "ufpr04_crop", "ufpr05_crop"]
COLORS = {"free": (82, 209, 17), "busy": (35, 42, 242), "review": (0, 182, 255),
          "vehicle": (250, 205, 12), "curb": (225, 103, 203)}
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

try:
    import cv2
    import joblib
    import numpy as np
    import torch
    import tkinter as tk
    from PIL import Image, ImageTk
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    from sklearn.svm import LinearSVC
    from tkinter import filedialog, messagebox, simpledialog, ttk
    from torch import nn
except ImportError as exc:
    raise SystemExit(f"Missing dependency ({exc}). Install Tk and run "
                     "python -m pip install -r requirements.txt") from exc


# region MEMBER_1   |   الليدر | دمج المشروع و HOG + SVM
# ابدأ من analyze ثم assess. ولشرح الطريقة التقليدية انتقل إلى hog_features.
# بتستلم الخريطة ودرجات الموديلات ومربعات العربيات، وبتسلّم الحالة النهائية للواجهة.
# python Smart_Parking_Team.py --check
# ==============================================================================

# --- 1A  |  HOG + Linear SVM ---
# بناخد اتجاهات الحواف في كل خلية، ونطبّع كل مجموعة خلايا قبل التصنيف.

WEIGHTS = ROOT / 'models/classical/hog_svm.joblib'

def hog_features(crop):
    gray = cv2.cvtColor(preprocess_crop(crop), cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    bins = np.floor(angle % 180 / 20).astype(int) % 9
    y, x = np.indices(gray.shape)
    cell = y // 8 * 8 + x // 8
    hist = np.bincount((cell * 9 + bins).ravel(), weights=magnitude.ravel(), minlength=576)
    hist = hist.reshape(8, 8, 9)
    blocks = np.concatenate([hist[:-1, :-1], hist[:-1, 1:], hist[1:, :-1], hist[1:, 1:]], axis=2)
    length = np.sqrt((blocks ** 2).sum(axis=2, keepdims=True) + 1e-06)
    return (blocks / length).ravel().astype(np.float32)

@lru_cache(maxsize=1)
def load_hog():
    if not WEIGHTS.exists():
        raise FileNotFoundError('Train first: python Smart_Parking_Team.py train-hog')
    return joblib.load(WEIGHTS)

def predict_hog(crop_bgr):
    return str(load_hog().predict([hog_features(crop_bgr)])[0])


# --- 1B  |  تدريب النموذج الأساسي ---

def train_hog():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('data/classification/train'))
    args = parser.parse_args()
    samples, labels = ([], [])
    for label in ('empty', 'occupied'):
        files = sorted((args.root / label).glob('*.jpg'))
        if not files:
            raise ValueError(f'Missing training class: {label}')
        for path in files:
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f'Unreadable: {path}')
            samples.append(hog_features(image))
            labels.append(label)
    model = LinearSVC(C=1, random_state=42, max_iter=10000).fit(np.stack(samples), labels)
    joblib.dump(model, WEIGHTS)
    print(f'Trained on {len(labels)} crops. Saved {WEIGHTS}')


# --- 1C  |  اختيار الموديل وخريطة الكاميرا ---
# المقارنة القديمة بتشغّل طريقة واحدة في كل مرة. التحليل الكامل بيجمع نتائج أكتر من موديل.

def classifier_for(name):
    return {"classical": predict_hog, "cnn32": predict_cnn, "mobile32": predict_mobile}[name]


MODELS = {'classical': ROOT / 'models/classical/hog_svm.joblib', 'cnn32': ROOT / 'models/classification/cnn32.pt', 'mobile32': ROOT / 'models/classification/mobile32.pt', 'yolo': ROOT / 'models/yolo/yolov8n.onnx'}
IOU_THRESHOLD = 0.3

def read_layout(path, frame):
    """Check the layout resolution and slot IDs."""
    layout = json.loads(Path(path).read_text(encoding='utf-8'))
    if layout['image_size'] != [frame.shape[1], frame.shape[0]]:
        raise ValueError('Use the original full image and its matching camera layout.')
    slots = layout['slots']
    if not slots or len({s['id'] for s in slots}) != len(slots):
        raise ValueError('Layout must contain unique, non-empty slot IDs.')
    return slots

def layout_path(image_path, specified=None):
    camera = Path(image_path).stem.split('_')[0].lower()
    known = {'ufpr04', 'ufpr05', 'pucpr'}
    if specified:
        stem = Path(specified).stem.lower()
        if stem == 'pucpr_extended':
            stem = 'pucpr'
        if camera in known and stem in known and (camera != stem):
            raise ValueError(f'Wrong layout for {camera}: {specified}')
        return Path(specified)
    if camera not in known:
        raise ValueError('Specify --slots for images without a camera prefix.')
    return Path('slots') / (camera + '.json')

def demo_layout(image_path, frame, specified=None, expanded=True):
    """Select the larger PUCPR map only for the live demo and CLI."""
    path = layout_path(image_path, specified)
    if expanded and path.resolve() == Path('slots/pucpr.json').resolve():
        path = path.with_name('pucpr_extended.json')
    return read_layout(path, frame)

@lru_cache(maxsize=None)
def predictor(name):
    if name not in MODELS:
        raise KeyError(name)
    if name == 'yolo':

        def run(frame, slots):
            base = [s for s in slots if not s.get('extension')]
            extra = [s for s in slots if s.get('extension')]
            original_boxes = detect_in_slot_area(detect, frame, base) if base else []
            extra_boxes = detect_extended(frame, extra) if extra else []
            states = {}
            for slot in slots:
                boxes = extra_boxes if slot.get('extension') else original_boxes
                rect = slot_box(slot)
                occupied = any((iou(rect, box[:4]) > IOU_THRESHOLD for box in boxes))
                states[slot['id']] = 'occupied' if occupied else 'empty'
            return states
    else:
        classify = classifier_for(name)

        def run(frame, slots):
            return {slot['id']: classify(crop_slot(frame, slot)) for slot in slots}
    return run


# --- 1D  |  المقارنة بين الطرق الأربع ---

GREEN, RED = ((0, 200, 0), (0, 0, 220))

def load_slots(path):
    """Read slots.json and return the list of slots."""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)['slots']

def process_frame(frame, slots, model_name='yolo'):
    """Classify every slot and draw the result.

    Returns (annotated_frame, result) with per-space predictions and counts.
    """
    annotated = frame.copy()
    states = predictor(model_name)(frame, slots)
    extra = [s['id'] for s in slots if s.get('extension')]
    if len(states) != len(slots) or any((x not in {'empty', 'occupied'} for x in states.values())):
        raise ValueError('Incomplete predictions')
    for slot in slots:
        pts = np.array(slot['polygon'], dtype=np.int32)
        color = RED if states[slot['id']] == 'occupied' else GREEN
        thin = slot.get('extension') and np.ptp(pts[:, 1]) < 40
        cv2.polylines(annotated, [pts], True, color, 1 if thin else 2, cv2.LINE_AA)
    total = len(slots)
    occupied = sum((1 for s in states.values() if s == 'occupied'))
    result = {'slots': states, 'total': total, 'occupied': occupied, 'empty': total - occupied}
    if extra:
        free_extra = sum((states[i] == 'empty' for i in extra))
        result['added'] = {'empty': free_extra, 'occupied': len(extra) - free_extra, 'total': len(extra)}
        result['original'] = {k: result[k] - result['added'][k] for k in ('empty', 'occupied', 'total')}
    else:
        cv2.putText(annotated, f"Available: {result['empty']} of {total}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    return (annotated, result)

def classic_photo():
    parser = argparse.ArgumentParser(description='Smart Parking Occupancy Detection')
    parser.add_argument('--image', required=True, help='path to input image')
    parser.add_argument('--slots', help='path to slots.json')
    parser.add_argument('--model', default='cnn32', choices=['mobile32', 'cnn32', 'classical', 'yolo'])
    parser.add_argument('--out', default='output.jpg', help='where to save the result')
    parser.add_argument('--original', action='store_true', help='Use the 100-space PUCPR map')
    args = parser.parse_args()
    if args.original and args.slots:
        parser.error('Choose --slots or --original')
    frame = cv2.imread(args.image)
    if frame is None:
        raise FileNotFoundError(args.image)
    slots = demo_layout(args.image, frame, args.slots, expanded=not args.original and (not args.slots))
    annotated, result = process_frame(frame, slots, args.model)
    if not cv2.imwrite(args.out, annotated):
        raise OSError(args.out)
    print(result)


# --- 1E  |  قرار الإشغال في النسخة الكاملة ---
# درجات التصنيف من الفرد ٥، وكشف المركبات من ٦، وربط كل مركبة بركنة من ٤. الحالات غير المحسومة بتظهر للمراجعة.

LIVE_MODELS = {'Hybrid Model': 'hybrid', 'HOG + SVM': 'classical', 'CNN 32': 'cnn32',
               'MobileNetV2': 'mobile32', 'YOLOv8n': 'yolo'}

def assess(im, table, boxes=None, method='hybrid'):
    if method not in LIVE_MODELS.values():
        raise ValueError('Unknown model')
    if method in ('classical', 'cnn32', 'mobile32'):
        return classify_map(im, validate(table, im), method)
    validate(table, im)
    if boxes is None:
        boxes = scan(im)
    regions = table.get('obstacles', [])
    min_area = table.get('min_area', 0)
    boxes = [b for b in boxes if (b[2] - b[0]) * (b[3] - b[1]) >= min_area and (not any((cv2.pointPolygonTest(np.float32(poly), ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), False) >= 0 for poly in regions)))]
    spaces = table['slots']
    matches = match(spaces, boxes)
    if method == 'yolo':
        return detector_map(im, spaces, boxes, matches)
    probs = probabilities(im, spaces)
    rows, used = [], set()
    for i, (slot, (pc, pm)) in enumerate(zip(spaces, probs)):
        score = 0.62 * pc + 0.38 * pm
        j, ov = matches.get(i, (None, 0))
        detected = j is not None and (ov >= 0.36 and boxes[j][4] >= 0.25 or (ov >= 0.28 and boxes[j][4] >= 0.53) or (ov >= 0.16 and boxes[j][4] >= 0.38 and slot.get('zone', '').startswith('Upper')))
        if detected:
            status = 'busy'
        elif slot.get('occluded'):
            status = 'busy' if score >= 0.9 and (j is not None or slot.get('zone') in ('West and centre', 'East edge', 'Canopy')) else 'review'
        elif score >= 0.64 or (score >= 0.44 and j is not None):
            status = 'busy'
        elif score <= 0.34 and j is None:
            status = 'free'
        else:
            status = 'review'
        rescued = False
        if status == 'review' and slot.get('occluded') and min(pc, pm) >= 0.99:
            rescued = center_support(im, slot)
            if rescued:
                status = 'busy'
        if j is not None and status == 'busy':
            used.add(j)
        rows.append(dict(id=slot['id'], polygon=slot['polygon'], status=status, cnn=round(pc, 5), mobile=round(pm, 5), box=j, center_confirmed=rescued, added=slot.get('added', False)))
    return dict(slots=rows, boxes=boxes, outside=[i for i in range(len(boxes)) if i not in used], curbs=[], method=method, size=[im.shape[1], im.shape[0]])


# --- 1F  |  مسار تحليل صورة جديدة ---
# ابدأ من analyze. هنا بنقرأ الصورة ونحدد الخريطة وبعدها نستدعي assess.

def classify_map(im, table, method):
    slots = table['slots']
    if method == 'classical':
        values = [predict_hog(crop_slot(im, s)) == 'occupied' for s in slots]
    else:
        values = single_scores(im, slots, method)
    rows = []
    for s, value in zip(slots, values):
        row = dict(id=s['id'], polygon=s['polygon'], added=s.get('added', False),
                   box=None, status='busy' if value >= .5 else 'free')
        if method != 'classical':
            row['cnn' if method == 'cnn32' else 'mobile'] = round(float(value), 5)
        rows.append(row)
    return dict(slots=rows, boxes=[], outside=[], curbs=[], method=method, size=list(im.shape[1::-1]))

def analyze(path, custom=None, method='hybrid'):
    frame = read_image(path)
    return analyze_frame(frame, path, custom, method)

def analyze_frame(frame, path, custom=None, method='hybrid'):
    if custom is None:
        name, table = recognize(frame, path)
    else:
        name, table = ('Custom map', validate(custom, frame))
    suggestions = []
    if table is None:
        table = dict(image_size=list(frame.shape[1::-1]), slots=[])
        name = 'New camera'
        suggestions = painted_rows(frame)
    result = timed_assessment(frame, table, method)
    result['layout'] = name
    result['suggestions'] = suggestions
    return (frame, result, table)

def photo_command():
    a = argparse.ArgumentParser()
    a.add_argument('image', type=Path)
    a.add_argument('--map', type=Path)
    a.add_argument('--method', choices=list(LIVE_MODELS.values()), default='hybrid')
    a.add_argument('--ids', action='store_true')
    a.add_argument('--out', type=Path, default=Path('analysis.png'))
    args = a.parse_args()
    cv2.setNumThreads(4)
    torch.set_num_threads(2)
    mapping = json.loads(args.map.read_text(encoding='utf-8-sig')) if args.map else None
    im, result, _ = analyze(args.image, mapping, args.method)
    if args.out.suffix.lower() not in ('.png', '.jpg', '.jpeg') or args.image.resolve() == args.out.resolve():
        a.error('Choose a new .png or .jpg path.')
    cv2.imencode(args.out.suffix, draw(im, result, show_ids=args.ids))[1].tofile(args.out)
    args.out.with_suffix('.json').write_text(json.dumps(result, indent=2))
    print(result['layout'], 'Vehicles', len(result['boxes']), 'Spaces', counts(result) if result['slots'] else 'unconfirmed')

# endregion


# region MEMBER_2   |   الداتا | PKLot وتقسيم الأيام وفحص الصور
# ابدأ من audit_dataset ثم regroup_dataset. ورّي الفريق ملف proposed_split.csv.
# بتتأكد من فصل الأيام، وتسلّم عينات التدريب والتحقق والتسميات للأفراد ٣ و٥ و٧.
# python Smart_Parking_Team.py audit
# ==============================================================================

# --- 2A  |  مصدر الصور وتحديد الكاميرا ---
# بنقرأ الصور الكاملة والصور المقصوصة من مجلدين منفصلين، وكل مجموعة ليها خريطة مناسبة.

def samples():
    return [p for group in ('own_samples', 'gallery', 'full_test')
            for p in sorted((PHOTOS / group).glob('*.jpg'))]

def sample_key(path):
    path = Path(path).resolve()
    if path.parent not in (PHOTOS / 'own_samples', PHOTOS / 'gallery', PHOTOS / 'full_test'):
        return None
    if path.parent.name == 'full_test' and path.name.startswith('ufpr04_'):
        return 'ufpr04_test'
    return path.name.split('_')[0] + ('_crop' if path.parent.name == 'gallery' else '')

def read_image(path):
    im = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None or min(im.shape[:2]) < 32:
        raise ValueError('Choose a readable photo at least 32 pixels wide and high.')
    return im


# --- 2B  |  تقسيم PKLot حسب يوم التصوير ---
# المفتاح هو الكاميرا والطقس واليوم. الدالة التالية بتتأكد إن صور نفس الكاميرا واليوم ما اتوزعتش على مجموعتين.

def regroup_dataset(archive):
    """Rebuild a split archive from the original team dataset and the day manifest."""
    rows = list(csv.DictReader(ROOT.joinpath('proposed_split.csv').open()))
    mapping = {(r['lot'].lower(), r['weather'].lower(), r['day']): r['split'] for r in rows}

    def target(name):
        parts = name.split('/')
        if name.endswith('/'):
            return None
        if name == 'data/splits/split_by_day.csv':
            return name
        if name.startswith('data/classification/'):
            idx = 2
        elif name.startswith(('data/detection/images/', 'data/detection/labels/')):
            idx = 3
        else:
            return name
        parts[idx] = mapping[tuple(parts[-1].lower().split('_')[:3])]
        return '/'.join(parts)
    with zipfile.ZipFile(archive) as src:
        names = [(n, target(n)) for n in src.namelist() if not n.endswith('/')]
        assert len(set((t for n, t in names))) == len(names)
        assert len([n for n, t in names if n.startswith('data/classification/') and n.endswith('.jpg')]) == 14856
        with zipfile.ZipFile('parking_regrouped.zip', 'x', zipfile.ZIP_DEFLATED, compresslevel=1) as out:
            for n, t in names:
                data = ROOT.joinpath('proposed_split.csv').read_bytes() if n == 'data/splits/split_by_day.csv' else src.read(n)
                out.writestr(t, data)


# --- 2C  |  التحقق من تقسيم الأيام ومحتويات المعرض ---

def audit_dataset():
    """Check the split by camera and day, plus the bundled gallery and its label files."""
    with (ROOT / "proposed_split.csv").open(encoding="utf-8-sig", newline="") as f:
        manifest = list(csv.DictReader(f))
    day_split = {}
    expected = collections.Counter()
    for row in manifest:
        key = (row["lot"].lower(), row["day"])
        split = row["split"]
        if day_split.setdefault(key, split) != split:
            raise ValueError(f"Camera/day in two splits: {key}")
        expected[split] += int(row["frames"])

    files = samples()
    observed = collections.Counter()
    identities = set()
    for p in files:
        digest = sha256(p.read_bytes()).hexdigest()
        if digest in identities:
            raise ValueError(f"Repeated image: {p.name}")
        identities.add(digest)
        key = sample_key(p)
        frame = read_image(p)
        validate(layout(key), frame)
        observed[key] += 1
        if p.parent.name == 'full_test':
            camera, weather, day, _ = p.stem.split('_', 3)
            if day_split.get((camera, day)) != 'test' or frame.shape[:2] != (720, 1280):
                raise ValueError(f'Invalid additional test scene: {p.name}')
        if key.endswith("_crop"):
            camera, weather, day, _ = p.stem.split("_", 3)
            if day_split.get((camera, day)) != "test":
                raise ValueError(f"Wrong test day: {p.name}")
            label = ROOT / "report/wide/labels" / p.with_suffix(".txt").name
            if not label.is_file():
                raise FileNotFoundError(label)

    if sum(v for k, v in observed.items() if k.endswith("_crop")) != expected["test"]:
        raise ValueError("The test gallery and day manifest have different counts.")
    print("Manifest frame counts", dict(expected))
    print("Gallery by layout", dict(observed))
    print("Distinct images", len(identities))
    return observed


# --- 2D  |  قراءة العينات المعلّمة للتدريب والتحقق ---
# دالة small_input من الفرد ٣ بتجهز الصورة. الفرد ٥ بيستخدم المصفوفات الناتجة في التدريب.

def load_training_split(archive, split):
    """Decode all images for a chosen split, with one class ID per image."""
    files = sorted(p for p in archive.namelist()
                   if p.startswith("data/classification/" + split + "/") and p.endswith(".jpg"))
    pixels = []
    labels = []
    for filename in files:
        image = cv2.imdecode(np.frombuffer(archive.read(filename), np.uint8), 1)
        if image is None:
            raise ValueError(f"Unreadable crop: {filename}")
        pixels.append(small_input(image))
        labels.append(CLASSES.index(filename.split("/")[3]))
    return torch.from_numpy(np.stack(pixels)), torch.tensor(labels), files

# endregion


# region MEMBER_3   |   المعالجة | تجهيز الصور و Augmentation وقياس السرعة
# ابدأ من preprocess_crop ثم augmentation_study وبعدها benchmark_model.
# بتسلّم الدوال للأفراد ١ و٥ و٦ وتبعت قياسات الزمن للفرد ٧. تجربة الإضاءة على HOG + SVM.
# python Smart_Parking_Team.py benchmark --images data/own_samples --slots auto --runs 1
# ==============================================================================

# --- 3A  |  تقليل التشويش وتحسين التباين والتطبيع ---
# الصور بتدخل بصيغة BGR. بنطبّق Gaussian Blur وCLAHE قبل التحويل لـ RGB. تجهيز YOLO بيحافظ على نسبة الأبعاد.

CLS_SIZE = 224
YOLO_SIZE = 640
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def resize_square(bgr, size=CLS_SIZE):
    """Resize to size x size. INTER_AREA is the best choice when shrinking."""
    return cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)

def denoise(bgr, kernel=3):
    """Gaussian blur against sensor noise. A 3x3 kernel keeps the car edges sharp."""
    return cv2.GaussianBlur(bgr, (kernel, kernel), 0)

def apply_clahe(bgr, clip_limit=2.0, tile=(8, 8)):
    """Local contrast equalisation on the lightness channel only.

    We work in LAB and touch only L, so the colours stay the same. This helps
    cloudy and dim parking images where empty and occupied spaces look alike.
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

def preprocess_crop(bgr, size=CLS_SIZE, use_blur=True, use_clahe=True):
    """Full preprocessing for one parking-space crop. Returns uint8 BGR size x size.

    Order: resize (cheap, and blur/CLAHE then work on the final resolution),
    then blur for noise, then CLAHE for contrast.
    """
    out = resize_square(bgr, size)
    if use_blur:
        out = denoise(out)
    if use_clahe:
        out = apply_clahe(out)
    return out

def letterbox(bgr, size=YOLO_SIZE, color=(114, 114, 114)):
    """Resize keeping the aspect ratio and pad the rest (YOLO input).

    Returns (canvas, scale, (pad_left, pad_top)). With scale and the padding,
    a box found on the canvas can be mapped back to the original frame:
        x_orig = (x_canvas - pad_left) / scale
        y_orig = (y_canvas - pad_top) / scale
    """
    h, w = bgr.shape[:2]
    scale = size / max(h, w)
    new_w, new_h = (round(w * scale), round(h * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(bgr, (new_w, new_h), interpolation=interp)
    canvas = np.full((size, size, 3), color, dtype=np.uint8)
    pad_left = (size - new_w) // 2
    pad_top = (size - new_h) // 2
    canvas[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = resized
    return (canvas, scale, (pad_left, pad_top))

def normalize(rgb_uint8):
    """uint8 RGB HxWx3 -> float32 HxWx3 in [0, 1], ImageNet mean/std applied."""
    x = rgb_uint8.astype(np.float32) / 255.0
    return (x - IMAGENET_MEAN) / IMAGENET_STD

def prepare_for_model(bgr_crop):
    """What the models receive at inference time: normalised float32 RGB 224x224.

    HOG uses the unnormalized image.
    Both neural classifiers use the same RGB normalization.
    """
    bgr = preprocess_crop(bgr_crop, CLS_SIZE)
    return normalize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

def small_input(img):
    return cv2.resize(prepare_for_model(img), (32, 32), interpolation=cv2.INTER_AREA)


# --- 3B  |  مقارنة التدريب مع تغييرات الإضاءة والظل وبدونها ---
# التجربة الموجودة بتقارن نسختين من HOG + SVM، والتغييرات بتتطبق على التدريب فقط.

def augmentation_study(archive):
    """Fit baseline and augmented HOG models on train, then compare on the same validation crops."""
    rng = np.random.default_rng(42)

    def augment(img):
        h, w = img.shape[:2]
        mask = np.ones((h, w), np.float32)
        cv2.fillPoly(mask, [np.int32([[0, 0], [int(w * rng.uniform(0.3, 0.95)), 0], [int(w * rng.uniform(0.05, 0.8)), h], [0, h]])], float(rng.uniform(0.4, 0.8)))
        return np.clip(img * mask[:, :, None] * rng.uniform(0.8, 1.25) + rng.uniform(-20, 20), 0, 255).astype('uint8')
    z = zipfile.ZipFile(archive)
    assert z.testzip() is None
    seen = {}
    counts = collections.Counter()
    A = []
    B = []
    Y = []
    V = []
    T = []
    names = []
    for p in sorted(z.namelist()):
        if not p.startswith('data/classification/') or not p.endswith('.jpg'):
            continue
        _, _, s, l, n = p.split('/')
        lot, weather, day = n.split('_')[:3]
        assert seen.setdefault((lot, day), s) == s
        counts[s, l] += 1
        if s == 'test':
            continue
        im = cv2.imdecode(np.frombuffer(z.read(p), np.uint8), 1)
        if s == 'train':
            A.append(hog_features(im))
            B.append(hog_features(augment(im)))
            Y.append(l)
        elif s == 'val':
            V.append(hog_features(im))
            T.append(l)
            names.append(n)
    print(counts, len(seen), flush=True)
    assert sum(counts.values()) == 14856
    rows = []
    for label, x, y in [('baseline', A, Y), ('lighting_shadow', A + B, Y + Y)]:
        m = LinearSVC(C=1, random_state=42, max_iter=10000).fit(np.stack(x), y)
        joblib.dump(m, WEIGHTS if label == 'baseline' else WEIGHTS.with_name('augmented.joblib'))
        pred = m.predict(V)
        true = np.array(T)
        with open('report/' + label + '_val.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['crop', 'dataset_label', 'prediction'])
            w.writerows(zip(names, T, pred))
        for subset, mask in [('all', np.ones(len(T), bool)), ('outside_flagged_day', np.array(['pucpr_sunny_2012-11-06' not in n for n in names]))]:
            t = true[mask]
            p = pred[mask]
            tn, fp, fn, tp = confusion_matrix(t, p, labels=['empty', 'occupied']).ravel()
            pr, re, f1, _ = precision_recall_fscore_support(t, p, average='binary', pos_label='occupied')
            row = dict(method=label, validation=subset, n=len(t), accuracy=(p == t).mean(), precision=pr, recall=re, F1=f1, TN=tn, FP=fp, FN=fn, TP=tp)
            print(row, flush=True)
            rows.append(row)
    with open('report/validation.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


# --- 3C  |  قياس زمن المعالجة وحجم الموديلات ---
# كل موديل بيسخن ٣ مرات. التوقيت من أول معالجة الصورة في الذاكرة لحد قرار الركنات، من غير قراءة الملفات أو الرسم.

WARMUP_CALLS = 3
OUT_CSV = os.path.join('report', 'benchmark_results.csv')

def timed_assessment(frame, table, method):
    started = time.perf_counter()
    result = assess(frame, table, method=method)
    result['seconds'] = time.perf_counter() - started
    result['occupancy_pct'] = occupancy_rate(result)
    return result

def time_comparison(frame, path, custom):
    name, table = recognize(frame, path) if custom is None else ('Custom map', validate(custom, frame))
    if not table or not table['slots']:
        raise ValueError('Set a map in Edit spaces or Load map before comparing models.')
    load_hog()
    load_cnn()
    load_mobile()
    load_yolo()
    results = {}
    for title, key in LIVE_MODELS.items():
        result = timed_assessment(frame, table, key)
        result.update(layout=name, suggestions=[])
        results[title] = result
    return results, table

def sync_device():
    """Wait until queued GPU work is finished, so the timer measures real compute."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()

def mock_adapter():
    """Fake model used only to test this script. It alternates empty/occupied."""

    def run(frame, slots):
        return {s['id']: 'occupied' if s['id'] % 2 else 'empty' for s in slots}
    return (run, [])

def model_adapter(name):
    path = MODELS[name]
    return (predictor(name), [path] if path.is_file() else [])
REGISTRY = {name: lambda key=name: model_adapter(key) for name in MODELS}
REGISTRY['mock'] = mock_adapter

def load_images(folder):
    """Every jpg/png in a folder, read once, so disk time is not measured."""
    paths = sorted(glob.glob(os.path.join(folder, '*.jpg')) + glob.glob(os.path.join(folder, '*.png')))
    if not paths:
        raise FileNotFoundError(f'No images in {folder}')
    frames = []
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            raise FileNotFoundError(p)
        frames.append(img)
    return (paths, frames)

def benchmark_model(name, frames, slots, runs):
    """Return a dict with mean ms per image, images per second and model size (MB)."""
    run, files = REGISTRY[name]()
    for _ in range(WARMUP_CALLS):
        run(frames[0], slots[0])
    timings_ms = []
    for _ in range(runs):
        for frame, layout in zip(frames, slots):
            sync_device()
            start = time.perf_counter()
            run(frame, layout)
            sync_device()
            timings_ms.append((time.perf_counter() - start) * 1000.0)
    mean_ms = statistics.mean(timings_ms)
    size_mb = sum((os.path.getsize(f) for f in files)) / (1024 * 1024) if files else 0.0
    return {'model': name, 'mean_ms_per_image': round(mean_ms, 2), 'median_ms_per_image': round(statistics.median(timings_ms), 2), 'images_per_second': round(1000.0 / mean_ms, 2), 'model_size_mb': round(size_mb, 2), 'samples': len(timings_ms)}

def print_table(rows):
    print('| model | mean ms / image | median ms / image | images / second | model size (MB) |')
    print('|---|---|---|---|---|')
    for r in rows:
        print(f"| {r['model']} | {r['mean_ms_per_image']} | {r['median_ms_per_image']} | {r['images_per_second']} | {r['model_size_mb']} |")

def write_csv(rows, path):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

def run_benchmark():
    parser = argparse.ArgumentParser(description='Speed benchmark of the occupancy methods')
    parser.add_argument('--images', required=True, help='folder with the full garage images')
    parser.add_argument('--slots', required=True, help='slots.json for these images')
    parser.add_argument('--models', default='classical,cnn32,mobile32,yolo', help='comma-separated: ' + ', '.join(REGISTRY))
    parser.add_argument('--runs', type=int, default=3, help='passes over all images')
    parser.add_argument('--out', default=OUT_CSV)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('runs must be positive')
    paths, frames = load_images(args.images)
    fixed = None if args.slots == 'auto' else args.slots
    slots = [read_layout(layout_path(p, fixed), frame) for p, frame in zip(paths, frames)]
    print(f'Machine: {platform.platform()} | Python {platform.python_version()} | OpenCV {cv2.__version__}')
    print(f'Images: {len(frames)} | slot counts: {sorted(set(map(len, slots)))} | runs: {args.runs}')
    rows = []
    for name in [m.strip() for m in args.models.split(',') if m.strip()]:
        if name not in REGISTRY:
            raise SystemExit(f"Unknown model '{name}'. Choose from: {', '.join(REGISTRY)}")
        print(f'Benchmarking {name} ...')
        try:
            rows.append(benchmark_model(name, frames, slots, args.runs))
        except ModuleNotFoundError as err:
            print(f'  skipped {name}: {err.name} not found (not pushed yet?)')
    if not rows:
        raise SystemExit('No model could be benchmarked.')
    print()
    print_table(rows)
    write_csv(rows, args.out)
    print(f'\nSaved {args.out}')

# endregion


# region MEMBER_4   |   الركنات | خرائط الكاميرات والمطابقة والعد وتحليل الأخطاء
# ابدأ من recognize وmatch ثم counts وdraw. اشرح إزاي بنتعامل مع ركنة محجوبة.
# بتربط مربعات فرد ٦ بالركنات وتسلم المطابقة لفرد ١. راجع الأخطاء مع فرد ٧.
# python Smart_Parking_Team.py photo data/own_samples/ufpr04_sunny_2012-12-07_17-12-25.jpg --out scene.png
# ==============================================================================

# --- 4A  |  حدود الركنة وقص الصورة وحساب IoU ---
# الركنة مضلع من أربع نقط. بنستخدم الزوايا لتصحيح الميل في الإضافات وبنقيس التقاطع عند ربط العربيات بالركنات.

CROP_SIZE = 224
CROP_PAD = 0.04
AREA_MARGIN = 15

def slot_box(slot):
    """Rectangle (x1, y1, x2, y2) around a slot polygon from slots.json."""
    pts = np.array(slot['polygon'], dtype=np.int32)
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    return (int(x1), int(y1), int(x2), int(y2))

def crop_box(image, box, size=CROP_SIZE):
    """Cut a box (plus the margin) out of the image and resize it to size x size.

    Returns None if the box falls outside the image.
    """
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    pad_x = int((x2 - x1) * CROP_PAD)
    pad_y = int((y2 - y1) * CROP_PAD)
    crop = image[max(0, y1 - pad_y):max(0, min(h, y2 + pad_y)), max(0, x1 - pad_x):max(0, min(w, x2 + pad_x))]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)

def crop_slot(frame, slot):
    """The crop of one parking space, as the classification models expect it."""
    if slot.get('extension'):
        points = np.float32(slot['polygon'])
        target = np.float32([[0, 0], [63, 0], [63, 63], [0, 63]])
        transform = cv2.getPerspectiveTransform(points, target)
        square = cv2.warpPerspective(frame, transform, (64, 64), borderMode=cv2.BORDER_REPLICATE)
        return cv2.resize(square, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)
    crop = crop_box(frame, slot_box(slot))
    if crop is None:
        raise ValueError('slot %s is outside the image' % slot['id'])
    return crop

def crop_to_area(image, boxes, margin=AREA_MARGIN):
    """Cut the image to the area holding all boxes, rounded outward to 16 px.

    Returns (cropped_image, (offset_x, offset_y)).
    """
    height, width = image.shape[:2]
    x1 = max(0, (min((b[0] for b in boxes)) - margin) // 16 * 16)
    y1 = max(0, (min((b[1] for b in boxes)) - margin) // 16 * 16)
    x2 = min(width, -(-(max((b[2] for b in boxes)) + margin) // 16) * 16)
    y2 = min(height, -(-(max((b[3] for b in boxes)) + margin) // 16) * 16)
    return (image[y1:y2, x1:x2], (x1, y1))

def detect_in_slot_area(detect, frame, slots):
    """Run detect() on the parking area only and return boxes in frame pixels."""
    area, (dx, dy) = crop_to_area(frame, [slot_box(s) for s in slots])
    return [(x1 + dx, y1 + dy, x2 + dx, y2 + dy, conf) for x1, y1, x2, y2, conf in detect(area)]

def iou(a, b):
    """Intersection over union of two boxes (x1, y1, x2, y2)."""
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# --- 4B  |  التحقق من الخريطة ---

@lru_cache(6)
def layout(key):
    if key not in KEYS:
        raise ValueError('Unknown map')
    return json.loads((LAYOUTS / (key + '.json')).read_text())

def validate(table, frame):
    h, w = frame.shape[:2]
    if list(table['image_size']) != [w, h]:
        raise ValueError('The map does not match the image dimensions.')
    if len({s['id'] for s in table['slots']}) != len(table['slots']):
        raise ValueError('Repeated slot ID')
    for s in table['slots'] + table.get('curbs', []):
        p = np.float32(s['polygon'])
        if p.shape != (4, 2) or not cv2.isContourConvex(p) or (not np.all((p >= 0) & (p < [w, h]))):
            raise ValueError('Invalid space boundary')
    return table


# --- 4C  |  تحديد زاوية التصوير وتصحيح المنظور ---
# بنقارن مع صور مرجعية باستخدام SIFT وRANSAC. الخطوط المقترحة في كاميرا جديدة محتاجة تأكيد.

def transform(table, matrix, im):
    h, w = im.shape[:2]

    def move(points):
        src = np.float32(points).reshape(1, -1, 2)
        return np.rint(cv2.perspectiveTransform(src, matrix)[0]).astype(int)
    result = dict(image_size=[w, h], slots=[], curbs=[], obstacles=[])
    for group in ('slots', 'curbs'):
        for s in table.get(group, []):
            p = move(s['polygon'])
            if np.all(p >= [-2, -2]) and np.all(p < [w + 2, h + 2]):
                p = p.clip([0, 0], [w - 1, h - 1]).astype('int32')
                if cv2.isContourConvex(p) and abs(cv2.contourArea(p)) >= 36:
                    result[group].append({**s, 'polygon': p.tolist()})
    for poly in table.get('obstacles', []):
        result['obstacles'].append(move(poly).tolist())
    result['min_area'] = table.get('min_area', 0) * abs(np.linalg.det(matrix[:2, :2]))
    return validate(result, im)

def camera_features(image):
    h, w = image.shape[:2]
    scale = min(1.0, 1152 / max(h, w))
    gray = cv2.cvtColor(cv2.resize(image, None, fx=scale, fy=scale), cv2.COLOR_BGR2GRAY)
    k, d = cv2.SIFT_create(nfeatures=1500, contrastThreshold=0.025).detectAndCompute(gray, None)
    return (np.float32([p.pt for p in k]) / scale, d)

@lru_cache(1)
def templates():
    files = [(sample_key(p), p) for p in sorted((PHOTOS / 'own_samples').glob('*.jpg'))]
    extra = next((PHOTOS / 'full_test').glob('ufpr04_*.jpg'), None)
    if extra:
        files.append(('ufpr04_test', extra))
    for camera in ('pucpr', 'ufpr04', 'ufpr05'):
        if not any(key == camera for key, _ in files):
            ref = next((PHOTOS / 'full_test').glob(camera + '_*.jpg'), None)
            if ref:
                files.append((camera, ref))
    files.extend(((p.stem + '_crop', p) for p in sorted((PHOTOS / 'references').glob('*.jpg'))))
    return [(key, *camera_features(read_image(p))) for key, p in files]

@lru_cache(1)
def fingerprints():
    index = ROOT / 'data/camera_index.json'
    if index.is_file():
        return json.loads(index.read_text(encoding='utf8'))
    info = ROOT / 'report/wide/scenes.json'
    if not info.exists():
        return {}
    return {v['sha256']: v['layout'] for v in json.loads(info.read_text()).values()}

def recognize(frame, path=None):
    if path:
        key = fingerprints().get(hashlib.sha256(path.read_bytes()).hexdigest())
        if key:
            return (key, validate(layout(key), frame))
    dst, d = camera_features(frame)
    if d is None or len(dst) < 16:
        return (None, None)
    h, w = frame.shape[:2]
    best = 0
    answer = (None, None)
    for key, src, ref in templates():
        pairs = cv2.BFMatcher().knnMatch(ref, d, k=2)
        good = [i for i, j in pairs if i.distance < 0.72 * j.distance]
        if len(good) < 12:
            continue
        a = np.float32([src[i.queryIdx] for i in good])
        b = np.float32([dst[i.trainIdx] for i in good])
        H, mask = cv2.findHomography(a, b, cv2.RANSAC, max(2.5, max(w, h) * 0.003))
        if H is None:
            continue
        valid = mask.ravel().astype(bool)
        n = valid.sum()
        if n < 12 or n < 0.45 * len(good):
            continue
        span = cv2.contourArea(cv2.convexHull(b[valid])) / (w * h)
        if span < 0.105:
            continue
        sx, sy = layout(key)['image_size']
        outline = cv2.perspectiveTransform(np.float32([[[0, 0], [sx, 0], [sx, sy], [0, sy]]]), H)[0]
        if not cv2.isContourConvex(outline) or cv2.contourArea(outline, oriented=True) < 0.48 * w * h:
            continue
        lengths = np.linalg.norm(np.roll(outline, -1, axis=0) - outline, axis=1)
        if np.max(lengths / np.roll(lengths, 2)) > 1.55:
            continue
        table = transform(layout(key), H, frame)
        quality = n * span
        if quality > best and len(table['slots']) >= 5:
            best = quality
            answer = (key + ' aligned', table)
    return answer

def row_polygons(corners, count):
    """Four ordered row corners, with edge 1-2 running across the bays."""
    quad = np.float32(corners)
    if quad.shape != (4, 2) or not cv2.isContourConvex(quad) or abs(cv2.contourArea(quad)) < 64 * count:
        raise ValueError('Use four corners around a convex row, in order.')
    matrix = cv2.getPerspectiveTransform(np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), quad)
    cells = []
    for j in range(count):
        l, r = (j / count, (j + 1) / count)
        cell = cv2.perspectiveTransform(np.float32([[[l, 0], [r, 0], [r, 1], [l, 1]]]), matrix)[0]
        p = np.rint(cell).astype('int32')
        if not cv2.isContourConvex(p) or cv2.contourArea(p) < 45:
            raise ValueError('The row is too small for this many spaces.')
        cells.append(p.tolist())
    return cells

def painted_rows(im):
    """Candidate bays between triples of painted stripes. Never count automatically."""
    h, w = im.shape[:2]
    scale = min(1.0, 1100 / max(w, h))
    im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 135), (180, 70, 255))
    yellow = cv2.inRange(hsv, (12, 70, 95), (40, 255, 255))
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    near = cv2.GaussianBlur(gray, (0, 0), 6)
    bright = cv2.subtract(gray, near) > 15
    paint = ((white | yellow) * bright).astype(np.uint8)
    m = max(20, round(max(im.shape) * 0.038))
    lines = cv2.HoughLinesP(paint, 1, np.pi / 180, threshold=max(16, int(m * 0.62)), minLineLength=m, maxLineGap=6)
    if lines is None:
        return []
    stripes = []
    for l in sorted(lines.reshape(-1, 4).astype(float), key=lambda t: -np.linalg.norm(t[:2] - t[2:])):
        a, b = (l[:2], l[2:])
        length = np.linalg.norm(b - a)
        center = (a + b) / 2
        d = (b - a) / length
        if any((abs(v @ d) > 0.97 and abs((center - c) @ np.array([-d[1], d[0]])) < 8 and (abs((center - c) @ d) < 0.5 * length) for c, v, _ in stripes)):
            continue
        stripes.append((center, d, length))
        if len(stripes) == 120:
            break
    cells = []
    for c, d, L in stripes:
        normal = np.array([-d[1], d[0]])
        group = []
        for u, v, k in stripes:
            gap = (u - c) @ normal
            if abs(d @ v) > 0.985 and abs((u - c) @ d) < 0.33 * L and (0.65 < k / L < 1.45) and (0.27 * L < abs(gap) < 0.87 * L):
                group.append((gap, u, v * np.sign(d @ v), k))
        left, right = [[e for e in group if e[0] * s > 0] for s in (-1, 1)]
        if not (left and right):
            continue
        p, q = [min(side, key=lambda e: abs(e[0])) for side in (left, right)]
        if min(abs(p[0] / q[0]), abs(q[0] / p[0])) < 0.65:
            continue
        for _, u, v, k in (p, q):
            pts = np.rint(np.array([c - 0.5 * d * L, u - 0.5 * v * k, u + 0.5 * v * k, c + 0.5 * d * L]) / scale).clip([0, 0], [w - 1, h - 1]).astype('int32')
            if not cv2.isContourConvex(pts):
                continue
            rect = slot_box({'polygon': pts})
            if any((iou(rect, slot_box({'polygon': b})) > 0.42 for b in cells)):
                continue
            cells.append(pts.tolist())
    return cells[:80]


# --- 4D  |  مطابقة المركبات وعدّ الركنات وتلوينها ---
# نفس العربية ما تتحسبش في ركنتين. الحالات الثلاث هي فاضي ومشغول ومحتاج مراجعة.

def match(spaces, boxes):
    pairs = []
    for i, s in enumerate(spaces):
        a, b, c, d = rect = slot_box(s)
        for j, box in enumerate(boxes):
            u, v, r, t, p = box
            if r <= a or t <= b or u >= c or (v >= d):
                continue
            overlap = iou(rect, box)
            dx, dy = (abs(u + r - a - c) / (2 * (c - a)), abs(v + t - b - d) / (2 * (d - b)))
            if overlap >= 0.24 and dx < 0.52 and (dy < 0.55) or (overlap >= 0.16 and dx < 0.36 and (v < b) and (b + (d - b) * 0.23 <= t <= d)):
                pairs.append((overlap + 0.13 * p - 0.15 * (dx + dy), i, j, overlap))
    matches, used = ({}, set())
    for _, i, j, overlap in sorted(pairs, reverse=True):
        if i not in matches and j not in used:
            matches[i] = (j, overlap)
            used.add(j)
    return matches

def detector_map(im, slots, boxes, matches):
    rows, used = [], set()
    for i, slot in enumerate(slots):
        j, overlap = matches.get(i, (None, 0))
        if j is not None:
            used.add(j)
        status = 'busy' if j is not None else ('review' if slot.get('occluded') else 'free')
        rows.append(dict(id=slot['id'], polygon=slot['polygon'], added=slot.get('added', False),
                         status=status, box=j))
    return dict(slots=rows, boxes=boxes, outside=[i for i in range(len(boxes)) if i not in used],
                curbs=[], method='yolo', size=list(im.shape[1::-1]))

def occupancy_rate(result):
    c = counts(result)
    n = c['busy'] + c['free']
    return round(100 * c['busy'] / n, 2) if n else None

def rate_text(result):
    rate = occupancy_rate(result)
    return 'N/A' if rate is None else f'{rate:.2f}%'

def counts(result):
    """The saved-report key 'review' is displayed as Unknown in the live viewer."""
    return {key: sum((s['status'] == key for s in result['slots'])) for key in ('free', 'busy', 'review')}

def draw(im, result, layer='Combined', show_ids=False):
    annotated = im.copy()
    if layer == 'Original':
        return annotated
    w = im.shape[1]
    thickness = max(2, round(w / 720))
    if layer in ('Combined', 'Spaces'):
        for s in result['slots']:
            if s['status'] == 'review':
                continue
            p = np.int32(s['polygon'])
            line = 1 if np.ptp(p[:, 0]) < 42 or np.ptp(p[:, 1]) < 39 else thickness
            cv2.polylines(annotated, [p], True, COLORS[s['status']], line, cv2.LINE_AA)
            if show_ids:
                x, y = np.mean(p, axis=0).astype(int)
                text = str(s['id'])
                font = cv2.FONT_HERSHEY_SIMPLEX
                scale = min(.53, max(.30, np.ptp(p[:, 0]) / (28 * len(text))))
                (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
                pos = (int(x - tw/2), int(y + th/2))
                for ink, weight in [((12, 18, 30), 3), ((255, 255, 255), 1)]:
                    cv2.putText(annotated, text, pos, font, scale, ink, weight, cv2.LINE_AA)
    if layer in ('Combined', 'Vehicles'):
        for j in result['outside'] if layer == 'Combined' else range(len(result['boxes'])):
            x, y, r, b, p = result['boxes'][j]
            cv2.rectangle(annotated, (x, y), (r, b), COLORS['vehicle'], 1 if r - x < 46 else thickness, cv2.LINE_AA)
    return annotated


# --- 4E  |  فحص الاختلاف بين القصّ المحفوظ والقصّ المعاد ---

def audit_crops(archive):
    """Measure pixel correlation on previously flagged crops."""
    z = zipfile.ZipFile(archive)
    d = json.load(open('slots/pucpr.json'))
    area, (x, y) = crop_to_area(np.zeros(d['image_size'][::-1], np.uint8), [slot_box(s) for s in d['slots']])
    print(area.shape, x, y)
    rows = []
    for path in sorted(Path('report/flagged_frames').glob('*.jpg')):
        frame = cv2.imread(str(path))
        print(frame.shape)
        for slot in d['slots']:
            name = path.stem + '_s%03d.jpg' % slot['id']
            labels = [l for l in ['empty', 'occupied'] if 'data/classification/val/' + l + '/' + name in z.NameToInfo]
            if not labels:
                continue
            l = labels[0]
            stored = cv2.imdecode(np.frombuffer(z.read('data/classification/val/' + l + '/' + name), np.uint8), 1)
            box = np.array(slot_box(slot)) - [x, y, x, y]
            rebuilt = crop_box(frame, box)
            score = np.corrcoef(stored.flatten()[::20], rebuilt.flatten()[::20])[0, 1]
            rows.append([name, l, round(score, 4)])
    with open('report/crop_audit.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['crop', 'label', 'pixel_correlation'])
        w.writerows(rows)
    print(len(rows), np.percentile([r[-1] for r in rows], [0, 10, 50, 90, 100]))

# endregion


# region MEMBER_5   |   التعلم العميق | CNN و MobileNetV2
# ابدأ من build_model وmobile ثم probabilities. التدريب موجود في train_cnn وtrain_mobile.
# بتستلم الصور بعد تجهيزها وتسلّم درجات الإشغال لفرد ١. التقييم عند فرد ٧.
# python Smart_Parking_Team.py classic-photo --model cnn32 --image data/own_samples/pucpr_sunny_2012-09-11_15-16-58.jpg --out cnn.png
# ==============================================================================

# --- 5A  |  بناء CNN وMobileNetV2 ---
# مدخل التصنيف ٣٢ × ٣٢، وخرج كل شبكة درجتين لفاضي ومشغول. معاملات MobileNetV2 هنا متدرّبة من الصفر بنصف العرض.

CLASSES = ['empty', 'occupied']
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def conv_block(in_ch, out_ch):
    """Convolution -> batch norm -> ReLU -> max pooling (halves the size)."""
    return nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(), nn.MaxPool2d(2))

def build_model(name, pretrained=True):
    """Build the two-class convolutional network."""
    if name == 'cnn':
        return nn.Sequential(conv_block(3, 16), conv_block(16, 32), conv_block(32, 64), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 2))
    raise ValueError(name)

def mobile():
    from torchvision.models import mobilenet_v2
    return mobilenet_v2(width_mult=0.5, num_classes=2)


# --- 5B  |  تدريب CNN ---

def train_cnn(path):
    import csv, zipfile
    torch.manual_seed(42)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    net = build_model('cnn', False).to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(net.parameters(), lr=0.002)
    loss_fn = torch.nn.CrossEntropyLoss()
    z = zipfile.ZipFile(path)
    x, y, _ = load_training_split(z, 'train')
    v, t, names = load_training_split(z, 'val')
    z.close()
    assert len(x) == 9816 and len(v) == 2520
    print(len(x), len(v))
    for epoch in range(6):
        net.train()
        for i in torch.randperm(len(y)).split(128):
            opt.zero_grad()
            loss = loss_fn(net(x[i].permute(0, 3, 1, 2)), y[i])
            loss.backward()
            opt.step()
        print('epoch', epoch + 1, flush=True)
    net.eval()
    torch.save(net.state_dict(), 'models/classification/cnn32.pt')
    with torch.no_grad():
        pred = torch.cat([net(b.permute(0, 3, 1, 2)).argmax(1) for b in v.split(128)])
    with open('report/cnn32_val.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['crop', 'dataset_label', 'prediction'])
        for p, a, b in zip(names, t, pred):
            w.writerow([p.split('/')[-1], CLASSES[a], CLASSES[b]])
    print(torch.bincount(2 * t + pred, minlength=4))


# --- 5C  |  تدريب MobileNetV2 ---

def train_mobile(path):
    import csv, zipfile
    torch.manual_seed(42)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    net = mobile().to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    loss_fn = torch.nn.CrossEntropyLoss()
    z = zipfile.ZipFile(path)
    x, y, _ = load_training_split(z, 'train')
    v, t, names = load_training_split(z, 'val')
    z.close()
    assert len(x) == 9816 and len(v) == 2520
    print(len(x), len(v))
    for epoch in range(10):
        net.train()
        for i in torch.randperm(len(y)).split(128):
            opt.zero_grad()
            loss = loss_fn(net(x[i].permute(0, 3, 1, 2)), y[i])
            loss.backward()
            opt.step()
        print('epoch', epoch + 1, loss.item(), flush=True)
    net.eval()
    torch.save(net.state_dict(), 'models/classification/mobile32.pt')
    with torch.no_grad():
        pred = torch.cat([net(b.permute(0, 3, 1, 2)).argmax(1) for b in v.split(128)])
    with open('report/mobile32_val.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['crop', 'dataset_label', 'prediction'])
        for p, a, b in zip(names, t, pred):
            w.writerow([p.split('/')[-1], CLASSES[a], CLASSES[b]])
    print(torch.bincount(2 * t + pred, minlength=4))


# --- 5D  |  تشغيل CNN ---

@lru_cache(1)
def load_cnn():
    m = build_model('cnn', False)
    m.load_state_dict(torch.load(MODELS['cnn32'], map_location='cpu', weights_only=True))
    return m.eval()

@torch.inference_mode()
def predict_cnn(im):
    return CLASSES[load_cnn()(torch.from_numpy(small_input(im)).permute(2, 0, 1)[None]).argmax().item()]


# --- 5E  |  تشغيل MobileNetV2 ---

@lru_cache(1)
def load_mobile():
    m = mobile()
    m.load_state_dict(torch.load(MODELS['mobile32'], map_location='cpu', weights_only=True))
    return m.eval()

@torch.inference_mode()
def predict_mobile(im):
    return CLASSES[load_mobile()(torch.from_numpy(small_input(im)).permute(2, 0, 1)[None]).argmax().item()]


# --- 5F  |  حساب احتمال الإشغال على دفعات ---
# كل صف في الناتج فيه درجتين لنفس الركنة. الفرد ١ بيستخدمهم مع نتيجة الكاشف.

def single_scores(im, spaces, method):
    if not spaces:
        return []
    model = load_cnn() if method == 'cnn32' else load_mobile()
    x = np.stack([small_input(crop_slot(im, s)) for s in spaces])
    batches = torch.from_numpy(x).permute(0, 3, 1, 2).split(128)
    with torch.inference_mode():
        return torch.cat([model(b).softmax(dim=1)[:, 1] for b in batches]).tolist()

def center_support(im, slot):
    quad = np.float32(slot['polygon'])
    center = quad.mean(axis=0)
    inner = np.rint(center + .78 * (quad - center)).astype(int).tolist()
    inside = dict(slot, polygon=inner, extension=True)
    gray = cv2.cvtColor(crop_slot(im, inside), cv2.COLOR_BGR2GRAY)
    low, q1, q3, high = np.percentile(gray, (5, 25, 75, 95))
    if high - low < 64 or q3 - q1 < 24:
        return False
    a, b = probabilities(im, [inside])[0]
    return min(a, b) >= .9

def probabilities(im, spaces):
    """Use the team's original preprocessing and evaluate the classifiers in batches."""
    if not spaces:
        return []
    import torch
    with torch.inference_mode():
        x = np.stack([small_input(crop_slot(im, s)) for s in spaces])
        batches = torch.from_numpy(x).permute(0, 3, 1, 2).split(128)

        def run(m):
            return torch.cat([m(b).softmax(dim=1)[:, 1] for b in batches]).numpy()
        cnn, mobile = (run(load_cnn()), run(load_mobile()))
    return [tuple(map(float, a)) for a in zip(cnn, mobile)]

# endregion


# region MEMBER_6   |   كشف المركبات | YOLOv8n وتجهيز العرض
# ابدأ من single_pass وscan. اعرض الفرق بين Vehicles وCombined في الواجهة.
# بتسلّم مربعات العربيات لفرد ٤. تجهيز المعرض والسلايدز معاك، وقياس السرعة مع فرد ٣.
# python Smart_Parking_Team.py gallery-html --preview preview.html
# ==============================================================================

# --- 6A  |  تحميل YOLOv8n واستخراج مربعات المركبات ---
# بنفك إحداثيات المربعات بعد تغيير مقاس الصورة، ونفلتر الفئات والنتائج المتداخلة.

@lru_cache(1)
def load_yolo():
    return cv2.dnn.readNetFromONNX(str(MODELS['yolo']))

def single_pass(frame):
    im, s, (dx, dy) = letterbox(frame, 640)
    net = load_yolo()
    net.setInput(cv2.dnn.blobFromImage(im, 1 / 255.0, swapRB=True))
    raw = net.forward()[0].T
    probs = raw[:, 4:]
    scores = probs.max(axis=1)
    ok = np.isin(probs.argmax(axis=1), [2, 5, 7]) & (scores >= 0.15)
    boxes = raw[ok, :4].copy()
    if not len(boxes):
        return []
    boxes[:, :2] -= boxes[:, 2:] / 2
    scores = scores[ok]
    keep = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), 0.15, 0.7)
    out = []
    for i in np.asarray(keep, dtype=int).flatten():
        x, y, w, h = boxes[i]
        out.append((max(0, round((x - dx) / s)), max(0, round((y - dy) / s)), min(frame.shape[1], round((x + w - dx) / s)), min(frame.shape[0], round((y + h - dy) / s)), float(scores[i])))
    return out

def detect(frame):
    h, w = frame.shape[:2]
    if w < 900 or h > 540:
        return single_pass(frame)
    combined = []
    for x0 in np.linspace(0, w - 480, 3, dtype=int):
        for a, b, c, d, score in single_pass(frame[:, x0:x0 + 480]):
            if a < 3 and x0 > 0 or (c > 477 and x0 + 480 < w):
                continue
            combined.append((int(a + x0), b, int(c + x0), d, score))
    if not combined:
        return []
    keep = cv2.dnn.NMSBoxes([[a, b, c - a, d - b] for a, b, c, d, _ in combined], [r[4] for r in combined], 0.15, 0.5)
    return [combined[i] for i in np.asarray(keep, dtype=int).flatten()]

def detect_extended(frame, slots):
    """Use overlapping tiles at the PUCPR scale, with more zoom at the far end."""
    height, width = frame.shape[:2]
    areas = [slot_box(s) for s in slots]
    candidates = []
    for top, bottom, size, count in [(0, 272, 352, 5), (154, 536, 448, 4), (389, 720, 512, 3)]:
        for left in np.linspace(0, width - size, count, dtype=int).tolist():
            right = left + size
            if not any((left <= x1 and x2 < right and (top <= y1) and (y2 < bottom) for x1, y1, x2, y2 in areas)):
                continue
            for x1, y1, x2, y2, score in single_pass(frame[top:bottom, left:right]):
                if left > 0 and x1 < 3 or (right < width and x2 > size - 3):
                    continue
                if top > 0 and y1 < 3 or (bottom < height and y2 > bottom - top - 3):
                    continue
                candidates.append((left + x1, top + y1, left + x2, top + y2, score))
    if not candidates:
        return []
    keep = cv2.dnn.NMSBoxes([[a, b, c - a, d - b] for a, b, c, d, _ in candidates], [r[4] for r in candidates], 0.15, 0.5)
    return [candidates[i] for i in np.asarray(keep, dtype=int).flatten()]


# --- 6B  |  مسح المشهد كله وتقليل التكرار ---
# مسح كامل، ونسخة بتباين أعلى، وأجزاء متداخلة للعربيات الصغيرة. الصناديق بتروح لدالة match عند فرد ٤.

def scan(frame, thorough=True):
    """Scan the entire scene even when there are no calibrated spaces."""
    h, w = frame.shape[:2]
    candidates = []

    def run(im, x=0, y=0, seam=False, flip=False):
        ih, iw = im.shape[:2]
        for l, t, r, b, p in single_pass(cv2.flip(im, 1) if flip else im):
            if flip:
                l, r = (iw - r, iw - l)
            if min(r - l, b - t) < 5 or max((r - l) / (b - t), (b - t) / (r - l)) > 5:
                continue
            if seam and (x and l < 4 or (y and t < 4) or (x + iw < w and r > iw - 4) or (y + ih < h and b > ih - 4)):
                continue
            candidates.append((x + l, y + t, x + r, y + b, p))
    run(frame)
    if thorough:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(10, 8)).apply(lab[:, :, 0])
        run(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), flip=True)
        side = max(465, int(max(w, h) / 4.2))

        def starts(length):
            if length <= side:
                return [0]
            count = int(np.ceil((length - side) / (0.73 * side))) + 1
            return np.linspace(0, length - side, count, dtype=int).tolist()
        if max(w, h) > side:
            for y in starts(h):
                for x in starts(w):
                    run(frame[y:y + side, x:x + side], x, y, seam=True)
    kept = []
    for a in sorted(candidates, key=lambda b: -b[4]):
        if a[4] < 0.28 and (not any((a is not b and iou(a, b) > 0.48 for b in candidates))):
            continue
        if any((iou(a, b) > 0.43 or nested(a, b) for b in kept)):
            continue
        kept.append(a)
    return [list(b[:4]) + [round(b[4], 4)] for b in kept]

def nested(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return inter > 0.79 * min(((r - l) * (d - t) for l, t, r, d, _ in (a, b)))


# --- 6C  |  تجهيز الصور والنتائج المحفوظة للعرض ---
# الصور المحفوظة للعرض السريع. زر Analyze بيعيد الحساب من الصورة.

def build(cache=None):
    start = time.monotonic()
    cv2.setNumThreads(4)
    torch.set_num_threads(2)
    output = ROOT / 'report/wide'
    output.mkdir(parents=True, exist_ok=True)
    data = {}
    summary = []
    for index, p in enumerate(samples()):
        im = read_image(p)
        key = sample_key(p)
        boxes = None
        if cache:
            file = Path(cache) / (p.stem + '.json')
            if file.exists():
                boxes = json.loads(file.read_text())
        res = assess(im, layout(key), boxes)
        res['layout'] = key
        res['sha256'] = sha256(p.read_bytes()).hexdigest()
        res['src'] = p.relative_to(ROOT).as_posix()
        data[p.name] = res
        summary.append(dict(file=p.name, layout=key, **counts(res), vehicles=len(res['boxes']), total=len(res['slots']), unassigned=len(res['outside']), curb_hints=len(res['curbs'])))
        if index % 30 == 0:
            print(index, round(time.monotonic() - start, 1), flush=True)
    assert len({r['sha256'] for r in data.values()}) == len(data)
    (output / 'scenes.json').write_text(json.dumps(data, separators=(',', ':')))
    with (output / 'gallery.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=summary[0].keys())
        w.writeheader()
        w.writerows(summary)
    print('Completed', len(data))

def gallery_command():
    parser = argparse.ArgumentParser()
    parser.add_argument('--boxes', help='Developer option for reusing detector outputs on identical files')
    build(parser.parse_args().boxes)


# --- 6D  |  تجهيز صور المقارنة القديمة ---

def rebuild():
    counts, original = ({}, {})
    out = Path('report/demo')
    out.mkdir(exist_ok=True, parents=True)
    for method, key in classic_methods.items():
        counts[key], original[key] = ({}, {})
        for p in classic_samples:
            camera = p.stem.split('_')[0]
            frame, r = analyze_classic(p, camera, method)
            assert cv2.imwrite(str(out / (key + '_' + p.name)), frame)
            counts[key][p.name] = [r['empty'], r['total']]
            if camera == 'pucpr':
                base_frame, base = analyze_classic(p, camera, method, False)
                assert base['total'] == 100 and r['total'] == 302
                assert all((r['slots'][i] == s for i, s in base['slots'].items()))
                assert cv2.imwrite(str(out / ('base_' + key + '_' + p.name)), base_frame)
                original[key][p.name] = [base['empty'], base['total']]
            else:
                original[key][p.name] = counts[key][p.name]
            print(key, p.name, r['empty'], r['total'], flush=True)
    for name, data in [('counts', counts), ('counts_original', original)]:
        Path('report/' + name + '.json').write_text(json.dumps(data, indent=2))


# --- 6E  |  إعداد معرض الصور التفاعلي ---

def make_gallery():
    """Build the full gallery or a portable sample preview."""
    report = ROOT / 'report/wide'
    data = json.loads((report / 'scenes.json').read_text())
    metrics = list(csv.DictReader((report / 'test_results.csv').open()))
    preview = '--preview' in sys.argv
    if preview:
        names = list(data)
        data = {k: data[k] for k in [names[i] for i in (5, 3, 2, 4, 0, 1, 48, 86, 98, 152, 194, 239)]}
        for r in data.values():
            r['src'] = 'data:image/jpeg;base64,' + base64.b64encode((ROOT / r['src']).read_bytes()).decode('ascii')
    html = """<!doctype html><html lang="ar" dir="rtl"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Smart Parking | عرض الجراج</title>
<style>
*{box-sizing:border-box}body{background:#081624;color:#f2f6ff;margin:auto;padding:22px 3%;max-width:1340px;font:16px/1.55 Tahoma,Arial,sans-serif}header,nav,section,footer{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}small{font-weight:700;color:#6be7c4;letter-spacing:2px;font-size:12px}h1{font-size:clamp(22px,3vw,34px);margin:0 0 12px}button,select{font:inherit;max-width:100%;border:1px solid #335068;background:#132b41;color:white;border-radius:8px;padding:7px 12px;cursor:pointer}button:hover{border-color:#60e2be}button.on{color:#002f28;background:#65dfc0}
section{margin:14px 0}section div{background:#142a3e;flex:1;min-width:105px;border-radius:12px;color:#bed1df;padding:10px 16px}b{display:block;font-size:25px}
figure{margin:10px 0;position:relative;overflow:hidden;direction:ltr;background:#112438}img{width:100%;display:block}svg{width:100%;height:100%;position:absolute;top:0;left:0}polygon,rect{cursor:pointer}polygon:hover,rect:hover{stroke:white;stroke-width:3;fill-opacity:.25}footer{font-size:14px;justify-content:flex-start;gap:16px}p{color:#c4d6e6}#caption{font-size:15px;min-height:24px;color:#8bf3d3}table{width:100%;border-collapse:collapse;white-space:nowrap}td,th{padding:11px;border-bottom:1px solid #284157;text-align:right}th{color:#9dc5d7}a{color:#74e1c8}#wide{flex:1}h2{font-size:22px}#view{justify-content:flex-start}
</style>
<header><div><small dir="ltr">SMART PARKING &nbsp; / &nbsp; PKLOT</small><h1>نتايج محفوظة للعرض بدون بايثون</h1></div>
<nav><button id="prev">السابق</button><span id="idx"></span><button id="next">التالي</button></nav></header>
<nav><select id="filter" aria-label="اختيار الكاميرا"><option value="">كل الكاميرات</option><option>PUCPR</option><option>UFPR04</option><option>UFPR05</option></select>
<select id="weather" aria-label="الطقس"><option value="">كل الأجواء</option><option value="sunny">شمس</option><option value="cloudy">غيوم</option><option value="rainy">مطر</option></select>
<select id="wide" dir="ltr" aria-label="الصورة"></select></nav>
<section><div>فاضية<b style="color:#76ec98" id="free"></b></div><div>مشغولة<b style="color:#ff918d" id="busy"></b></div><div>غير محسومة<b style="color:#ccdbed" id="review"></b></div><div>كل الركنات<b id="total"></b></div><div>المركبات المكتشفة<b style="color:#6ae1ff" id="vehicles"></b></div></section>
<nav id="view"><button class="on">الكل</button><button>المركبات فقط</button><button>الركنات فقط</button><button>الصورة الأصلية</button></nav>
<figure><img id="photo" alt="صورة الجراج"><svg id="overlay" xmlns="http://www.w3.org/2000/svg"></svg></figure>
<footer><span style="color:#7aed8c">● فاضية</span><span style="color:#ff918d">● مشغولة</span><span>غير محسومة من غير إطار</span><span style="color:#6ae1ff">● مركبة مكتشفة</span></footer>
<p id="rate"></p><p id="caption"></p>
<p>الأزرق في عرض الكل يوضّح المركبات اللي ما اتربطتش بركنة مشغولة. المركبات في الممرات وعلى الطريق بتدخل في عدد المركبات المكتشفة فقط. الركنة غير المحسومة بتفضل من غير إطار وبتستبعد من نسبة الإشغال. النتائج محفوظة للعرض، وتشغيل البرنامج على صورة جديدة متاح من Start_Demo.cmd بعد فك ضغط المشروع.</p>
<h2>اختبار الركنات الأصلية على ٢٦٧ صورة مقصوصة</h2>
<div style="overflow:auto"><table><thead><tr><th>الكاميرا</th><th>الصور</th><th>الحالات</th><th>صحيح</th><th>للمراجعة</th><th>مشغولة ظهرت فاضية</th><th>فاضية ظهرت مشغولة</th><th>دقة القرارات المحسومة</th></tr></thead><tbody id="rows"></tbody></table></div>
<p>المرجع هو ملفات الداتا اللي جهّزها الفريق. الحالات المعلّمة للمراجعة مستبعدة من دقة القرارات المحسومة. النسب دي ما بتقيسش دقة كشف كل المركبات أو الركنات الإضافية أو أي كاميرا جديدة.</p>
LINKS
<script>
const [scenes,results]=DATA;
const el=k=>document.getElementById(k),select=el('wide'),g=el('overlay');
let mode=0;
const colors={free:'#13e14f',busy:'#ff292e',review:'#ffba13',vehicle:'#00d7ff',curb:'#ea69dd'};
const arabic={free:'فاضية',busy:'مشغولة',review:'للمراجعة'};
function list(){
 let selected=select.value||'ufpr04_sunny_2012-12-07_17-12-25.jpg';
 select.replaceChildren();
 for(const name of Object.keys(scenes))if(name.startsWith(el('filter').value.toLowerCase())&&name.includes(el('weather').value)){
  select.add(new Option(name.replace('.jpg','').replaceAll('_',' '),name));
 }
 if(!select.options.length){el('weather').value='';list();return}
 if([...select.options].some(o=>o.value===selected))select.value=selected;
 draw();
}
function mark(type,attr,kind,title,thin=false){
 const o=document.createElementNS(g.namespaceURI,type);
 for(const [key,v] of Object.entries(attr))o.setAttribute(key,v);
 for(const [k,v] of Object.entries({fill:colors[kind],'fill-opacity':.025,stroke:colors[kind],'stroke-width':thin?1.3:2.5,'stroke-linejoin':'round'}))o.setAttribute(k,v);
 o.onclick=()=>el('caption').textContent=title;
 g.appendChild(o)
}
function draw(){
 const scene=scenes[select.value], slots=scene.slots;
 el('idx').textContent=(select.selectedIndex+1)+' / '+select.options.length;
 for(const s of ['free','busy','review'])el(s).textContent=slots.filter(v=>v.status===s).length;
 const decided=slots.filter(v=>v.status!=='review').length;
 el('rate').textContent='الإشغال من الركنات المحسومة  '+(decided?(100*slots.filter(v=>v.status==='busy').length/decided).toFixed(2)+'%':'—');
 el('total').textContent=slots.length;el('vehicles').textContent=scene.boxes.length;
 el('photo').src=scene.src;g.replaceChildren();g.setAttribute('viewBox','0 0 '+scene.size.join(' '));
 el('caption').textContent=(scene.layout.includes('_crop')?'صورة مقصوصة من الاختبار':'صورة كاملة')+' • اضغط على أي تحديد لعرض تفاصيله.';
 if(mode===0||mode===2)for(const s of slots)if(s.status!=='review')mark('polygon',{points:s.polygon.map(p=>p.join(',')).join(' ')},s.status,'ركنة رقم '+s.id+' • '+arabic[s.status]+' • '+(s.added?'مضافة':'أصلية'),Math.abs(s.polygon[0][0]-s.polygon[1][0])<43);
 if(mode===0||mode===1)scene.boxes.forEach(([x,y,r,b,c],i)=>{
  if(mode===0&&!scene.outside.includes(i))return;
  mark('rect',{x,y,width:r-x,height:b-y},'vehicle','مركبة مكتشفة • درجة ثقة الكاشف '+Math.round(100*c)+'%',r-x<44);
 });



}
[...el('view').children].forEach((btn,k)=>btn.onclick=()=>{mode=k;for(const b of el('view').children)b.classList.toggle('on',btn===b);draw()});
function step(delta){select.selectedIndex=(select.selectedIndex+delta+select.options.length)%select.options.length;draw()}
el('prev').onclick=()=>step(-1);el('next').onclick=()=>step(1);
el('filter').onchange=el('weather').onchange=list;select.onchange=draw;
for(const r of results){
 let tr=el('rows').insertRow();
 for(const v of [r.camera.toUpperCase(),r.frames,r.total,r.correct,r.review,r.false_vacant,r.false_occupied,(r.accuracy_answered*100).toFixed(2)+'%'])tr.insertCell().textContent=v
}
list();
</script></html>"""
    links = '<p><a href="report/wide/gallery.csv">ملخص الصور</a> &nbsp; / &nbsp; <a href="report/wide/test_by_slot.csv">نتيجة كل ركنة</a> &nbsp; / &nbsp; <a href="Classic.html">مقارنة الموديلات الأصلية</a></p>'
    dest = Path(sys.argv[sys.argv.index('--preview') + 1]) if preview else ROOT / 'Demo.html'
    dest.write_text(html.replace('LINKS', '' if preview else links).replace('=DATA;', '=' + json.dumps([data, metrics], separators=(',', ':')) + ';'), encoding='utf8')


# --- 6F  |  إعداد صفحة مقارنة الموديلات ---

def make_classic():
    """Generate the classic comparison from the saved results."""
    counts = json.loads(Path('report/counts.json').read_text())
    base = json.loads(Path('report/counts_original.json').read_text())
    extension = {r['model']: r for r in csv.DictReader(open('report/extension/results.csv')) if r['set'] == 'check' and r['subset'] == 'all'}
    names = {'classical': 'HOG + SVM', 'cnn32': 'CNN 32', 'mobile32': 'MobileNetV2 0.5', 'yolo': 'YOLOv8n'}
    times = {r['model']: r for r in csv.DictReader(open('report/timing_v5.csv'))}
    test = {r['model']: r for r in csv.DictReader(open('report/test_results.csv')) if r['scope'] == 'pucpr'}
    assert names.keys() == times.keys() == test.keys() == counts.keys()
    for m in names:
        for path in counts[m]:
            assert Path('report/demo/' + m + '_' + path).exists()
    html = """<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Parkview | PKLot</title>
<style>
*{box-sizing:border-box}body{background:#0b1720;color:#edf4f6;font:15px system-ui;margin:0 auto;padding:3vw;max-width:1320px}header,.bar,.metrics{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}h1{font-size:clamp(24px,3vw,38px);margin:8px 0 18px;letter-spacing:-1px}small{color:#8dcfc8;font-weight:650;letter-spacing:2px}p{color:#afc5d1;line-height:1.6}select,button{font:inherit;font-weight:600;color:white;background:#1b3342;border:1px solid #345064;border-radius:9px;padding:11px;cursor:pointer;max-width:100%}button.active,button:hover{color:#09212a;background:#57e4ca}nav{display:flex;gap:6px;flex-wrap:wrap}.metrics{margin:18px 0}.metrics div{flex:1;background:#152934;border-radius:12px;padding:14px 18px;color:#afc5d1;min-width:130px}b{display:block;color:white;font-size:26px}img{width:100%;border-radius:10px;display:block}table{width:100%;text-align:right;border-collapse:collapse;white-space:nowrap}td,th{border-bottom:1px solid #2c4554;padding:14px 8px}th{color:#a6c0cf}td:first-child,th:first-child{text-align:left}tr.on{background:#153a41;color:#7af7dd}section{overflow:auto}h2{margin-top:30px}a{color:#65decc}</style>
<header><div><small>PKLOT &nbsp; / &nbsp; COMPUTER VISION</small><h1>Parking occupancy</h1></div><select id=scene aria-label="Choose a camera frame"></select></header>
<div class=bar><nav id=tabs></nav><label id=toggle><input type=checkbox id=expand checked> Extended PUCPR</label><button id=raw>Show original</button></div>
<div class=metrics><div>Available<b id=free style="color:#63e1b6"></b></div><div>Occupied<b id=busy style="color:#ff9989"></b></div><div>Total spaces<b id=total></b></div><div>Predicted occupancy<b id=rate></b></div></div>
<p id=scope></p><img id=photo alt="Selected parking frame"><p>Saved predictions on six sample frames. Green outlines mark available spaces. Red outlines mark occupied spaces. Use Start_Classic.cmd to analyze a new frame from a supported camera.</p>
<h2>Additional spaces &middot; Visual review</h2>
<p>15 separate cropped frames cover 28 of the 202 new spaces in full. Three unclear observations are excluded. The references come from an AI visual review and need human verification. The far rows and curb are outside these test crops.</p>
<section><table><thead><tr><th>Method</th><th>Agreement</th><th>Correct / reviewed</th><th>False vacancies</th><th>False occupied</th></tr></thead><tbody id=addedRows></tbody></table></section>
<p><a href="PUCPR_Review.html">Explore errors on each frame (Arabic)</a> &nbsp; / &nbsp; <a href="report/extension/id_map.jpg">Numbered map</a> &nbsp; / &nbsp; <a href="report/extension/results.csv">Scores by zone</a></p>
<h2>Original PUCPR map &middot; 100 spaces</h2><p>Only the original layouts are used in the timing table. 1,500 spaces across 15 frames from three held-out days. A false vacancy means an occupied space was reported as available. Timing uses all six demo frames on the same CPU.</p>
<section><table><thead><tr><th>Method</th><th>Accuracy</th><th>F1</th><th>False vacancies</th><th>Mean ms / frame</th><th>FPS</th></tr></thead><tbody id=rows></tbody></table></section>
<p><a href="report/cnn_errors/index.html">CNN errors</a> &nbsp; / &nbsp; <a href="report/test_results.csv">Test results</a> &nbsp; / &nbsp; <a href="report/test_predictions.csv">Per-space predictions</a> &nbsp; / &nbsp; <a href="report/visual_review.csv">Separate validation review</a></p>
<script>
const [labels,counts,results,times,base,additional]=DATA;
const el=id=>document.getElementById(id),scene=el('scene');
let key='cnn32',original=false;
for(const n of Object.keys(counts.cnn32).sort()){scene.add(new Option(n.slice(0,-4).replaceAll('_',' ').toUpperCase(),n))}
scene.selectedIndex=2;
const pct=v=>(Number(v)*100).toFixed(2)+'%';
for(const [m,title] of Object.entries(labels)){
 const b=document.createElement('button');b.textContent=title;b.id='btn'+m;b.onclick=()=>{key=m;original=false;refresh()};el('tabs').append(b);
 const a=additional[m],ar=el('addedRows').insertRow();ar.id='added'+m;
 for(const x of [title,pct(a.accuracy),a.correct+' / '+a.n,a.FN,a.FP])ar.insertCell().textContent=x;
 const r=results[m],t=times[m],tr=el('rows').insertRow();tr.id='row'+m;
 for(const x of [title,pct(r.accuracy),pct(r.F1),r.FN,t.mean_ms_per_image,t.images_per_second])tr.insertCell().textContent=x;
}
function refresh(){
 const pu=scene.value.startsWith('pucpr_'), old=pu&&!el('expand').checked;
 el('toggle').hidden=!pu;
 const [free,total]=(old?base:counts)[key][scene.value];
 const f=base[key][scene.value][0];
 el('scope').textContent=(pu&&!old)?'Available in original map   '+f+' / 100     •     Available in added rows   '+(free-f)+' / 202.   Check the distant rows, curb and trees visually.':'Original camera map';
 for(const m of Object.keys(labels)){el('btn'+m).classList.toggle('active',m===key);el('added'+m).classList.toggle('on',m===key);el('row'+m).classList.toggle('on',m===key)}
 el('free').textContent=free;el('busy').textContent=total-free;el('total').textContent=total;el('rate').textContent=Math.round(100*(total-free)/total)+'%';
 el('photo').src=(original?'data/own_samples/':'report/demo/'+(old?'base_':'')+key+'_')+scene.value;el('raw').textContent=original?'Show predictions':'Show original';
}
el('expand').onchange=refresh;scene.onchange=refresh;el('raw').onclick=()=>{original=!original;refresh()};refresh()
</script></html>"""
    Path('Classic.html').write_text(html.replace('=DATA;', '=' + json.dumps([names, counts, test, times, base, extension]) + ';'), encoding='utf8')

# endregion


# region MEMBER_7   |   التقييم | الدقة و F1 ومراجعة النتائج
# ابدأ من evaluate_full_scene ثم test_original_models. راجع test_by_slot.csv مع فرد ٤.
# بتقارن التوقعات بالتسميات، وتفصل الحالات اللي محتاجة مراجعة، وتسلّم الجداول للتقرير والعرض.
# python Smart_Parking_Team.py evaluate
# ==============================================================================

# --- 7A  |  تقييم النسخة الكاملة ---
# بنقارن الركنات الأصلية فقط. بنفصل عدد الحالات المتروكة للمراجعة عن دقة الحالات المحسومة.

WIDE_REPORT = ROOT / 'report/wide'

def paired_full_check(data, rows):
    references = {(r['file'], int(r['id'])):r['reference'] for r in rows}
    checks = []
    with (ROOT / 'data/full_test_manifest.csv').open(encoding='utf-8-sig') as handle:
        pairs = [r for r in csv.DictReader(handle) if r['same_moment_crop']]
    for pair in pairs:
        original, crop = pair['file'], pair['same_moment_crop']
        frame = read_image(ROOT / data[original]['src'])
        area = read_image(ROOT / data[crop]['src'])
        _, similarity, _, offset = cv2.minMaxLoc(cv2.matchTemplate(frame, area, cv2.TM_CCOEFF_NORMED))
        if similarity < .99:
            raise ValueError('Could not confirm paired image ' + original)
        ref = {s['id']:s for s in data[crop]['slots'] if not s['added']}
        decisions = [s for s in data[original]['slots'] if not s['added']]
        if len(ref) != len(decisions):
            raise ValueError('Different reference sizes for ' + original)
        for slot in decisions:
            idx = slot['id']
            if not np.allclose(np.int32(ref[idx]['polygon']) + offset, slot['polygon'], atol=1):
                raise ValueError('Misaligned space ' + original + ' / ' + str(idx))
            checks.append(dict(file=original, crop=crop, space=idx, reference=references[crop,idx],
                               prediction=slot['status'], offset_x=offset[0], offset_y=offset[1]))
    if not checks:
        return
    with (WIDE_REPORT / 'paired_full_check.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(checks[0]))
        writer.writeheader()
        writer.writerows(checks)
    correct=sum(c['reference']==c['prediction'] for c in checks)
    unknown=sum(c['prediction']=='review' for c in checks)
    print('Paired full frames (same timestamps, counted separately)', len(pairs),
          'cases',len(checks),'correct',correct,'unknown',unknown)

def evaluate_full_scene():
    data = json.loads((WIDE_REPORT / 'scenes.json').read_text())
    rows = []
    for name, r in data.items():
        if not r['layout'].endswith('_crop'):
            continue
        camera = name.split('_')[0]
        width, height = r['size']
        spaces = {s['id']: s for s in r['slots'] if not s['added']}
        assert len(spaces) == {'pucpr': 100, 'ufpr04': 28, 'ufpr05': 40}[camera]
        occupied = set()
        label = (WIDE_REPORT / 'labels' / Path(name).with_suffix('.txt')).read_text()
        for line in label.splitlines():
            if not line.strip():
                continue
            _, x, y, w, h = map(float, line.split())
            rect = ((x - w / 2) * width, (y - h / 2) * height, (x + w / 2) * width, (y + h / 2) * height)
            overlap, idx = max(((iou(slot_box(s), rect), i) for i, s in spaces.items()))
            if overlap < 0.6 or idx in occupied:
                raise ValueError((name, idx, overlap, rect))
            occupied.add(idx)
        for idx, s in spaces.items():
            rows.append(dict(camera=camera, file=name, id=idx, reference='busy' if idx in occupied else 'free', prediction=s['status']))
    paired_full_check(data, rows)
    results = []
    for cam in ['pucpr', 'ufpr04', 'ufpr05', 'all']:
        group = [r for r in rows if cam == 'all' or r['camera'] == cam]
        review = sum((r['prediction'] == 'review' for r in group))
        correct = sum((r['prediction'] == r['reference'] for r in group))
        fn = sum((r['reference'] == 'busy' and r['prediction'] == 'free' for r in group))
        fp = sum((r['reference'] == 'free' and r['prediction'] == 'busy' for r in group))
        n = len(group)
        assert review + fn + fp + correct == n
        result = dict(camera=cam, frames=len({r['file'] for r in group}), total=n, review=review, answered=n - review, correct=correct, false_vacant=fn, false_occupied=fp, coverage=round((n - review) / n, 6), accuracy_answered=round(correct / (n - review), 6), correct_over_total=round(correct / n, 6))
        print(result)
        results.append(result)
    for filename, table in [('test_by_slot.csv', rows), ('test_results.csv', results)]:
        with (WIDE_REPORT / filename).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=table[0].keys())
            w.writeheader()
            w.writerows(table)


# --- 7B  |  تقييم الموديلات المنفردة على أيام الاختبار ---
# الإيجابي معناه مشغول. FN حالة عربية موجودة واتقال إن المكان فاضي. المقارنة الرباعية هنا لكاميرا PUCPR.

def test_original_models(path):
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    z = zipfile.ZipFile(path)
    methods = ['classical', 'cnn32', 'mobile32', 'yolo']
    classifiers = [classifier_for(m) for m in methods[:-1]]
    files = sorted((p for p in z.namelist() if p.startswith('data/classification/test/') and p.endswith('.jpg')))
    assert len(files) == 2520

    def read(p):
        return cv2.imdecode(np.frombuffer(z.read(p), np.uint8), 1)
    d = json.load(open('slots/pucpr.json'))
    slots = d['slots']
    area, (dx, dy) = crop_to_area(np.zeros(d['image_size'][::-1], np.uint8), [slot_box(s) for s in slots])
    cache = {}
    rows = []
    for p in files:
        name = p.split('/')[-1]
        stem, idx = name[:-4].rsplit('_s', 1)
        image = read(p)
        row = [name, p.split('/')[3]] + [fn(image) for fn in classifiers]
        if stem.startswith('pucpr_'):
            if stem not in cache:
                frame = read('data/detection/images/test/' + stem + '.jpg')
                assert frame.shape[:2] == area.shape
                boxes = [(x + dx, y + dy, u + dx, v + dy) for x, y, u, v, _ in detect(frame)]
                cache[stem] = {s['id']: any((iou(slot_box(s), b) > 0.3 for b in boxes)) for s in slots}
            row.append('occupied' if cache[stem][int(idx)] else 'empty')
        else:
            row.append('')
        rows.append(row)
    assert len(cache) == 15 and len({r[0] for r in rows}) == 2520
    with open('report/test_predictions.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['crop', 'archived_label'] + methods)
        w.writerows(rows)
    with open('report/test_results.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['scope', 'model', 'n', 'accuracy', 'precision', 'recall', 'F1', 'TN', 'FP', 'FN', 'TP'])
        for group in ['pucpr', 'all', 'ufpr04', 'ufpr05']:
            subset = [r for r in rows if group == 'all' or r[0].startswith(group + '_')]
            for i, m in enumerate(methods, 2):
                if any((not r[i] for r in subset)):
                    continue
                tn, fp, fn, tp = [sum((r[1] == a and r[i] == b for r in subset)) for a in ['empty', 'occupied'] for b in ['empty', 'occupied']]
                w.writerow([group, m, len(subset), (tn + tp) / len(subset), tp / max(1, tp + fp), tp / max(1, tp + fn), 2 * tp / max(1, 2 * tp + fp + fn), tn, fp, fn, tp])


# --- 7C  |  تقييم YOLO على بيانات التحقق ---

def evaluate_yolo_validation(archive):
    """Evaluate the validation crop boxes."""
    z = zipfile.ZipFile(archive)
    rows = list(csv.DictReader(open('report/baseline_val.csv')))
    out = []
    cache = {}
    for r in rows:
        if not r['crop'].startswith('pucpr_'):
            continue
        name, idx = r['crop'][:-4].rsplit('_s', 1)
        if name not in cache:
            layout = json.load(open('slots/' + name.split('_')[0] + '.json'))
            slots = layout['slots']
            area, (dx, dy) = crop_to_area(np.zeros(layout['image_size'][::-1], np.uint8), [slot_box(s) for s in slots])
            frame = cv2.imdecode(np.frombuffer(z.read('data/detection/images/val/' + name + '.jpg'), np.uint8), 1)
            assert frame.shape[:2] == area.shape, (name, area.shape, frame.shape)
            boxes = [(a + dx, b + dy, c + dx, d + dy) for a, b, c, d, _ in detect(frame)]
            cache[name] = {s['id']: any((iou(slot_box(s), box) > 0.3 for box in boxes)) for s in slots}
        out.append([r['crop'], r['dataset_label'], 'occupied' if cache[name][int(idx)] else 'empty'])
    with open('report/yolo_val.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['crop', 'dataset_label', 'prediction'])
        w.writerows(out)
    print(len(cache), len(out))


# --- 7D  |  مقارنة الدقة وقياس F1 ---

def compare_validation():
    """Compare matching validation decisions across models."""
    def data(m):
        with open('report/' + m + '_val.csv') as f:
            return {r['crop']: (r['dataset_label'], r['prediction']) for r in csv.DictReader(f)}
    models = {m: data(m) for m in ('baseline', 'cnn32', 'yolo')}
    base = models['baseline']
    assert set(base) == set(models['cnn32'])
    common = set(models['yolo'])
    assert len(common) == 1500 and common.issubset(base)
    with open('report/comparison.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['scope', 'model', 'count', 'accuracy', 'precision', 'recall', 'F1', 'TN', 'FP', 'FN', 'TP'])
        for scope, names in [('all_val', set(base)), ('PUCPR', common), ('PUCPR_without_2012-11-06', {n for n in common if '2012-11-06' not in n})]:
            for m, d in models.items():
                if not names.issubset(d):
                    continue
                assert all((d[n][0] == base[n][0] for n in names))
                tn, fp, fn, tp = [sum((d[n] == (t, p) for n in names)) for t in ('empty', 'occupied') for p in ('empty', 'occupied')]
                w.writerow([scope, m, len(names), (tn + tp) / len(names), tp / (tp + fp), tp / (tp + fn), 2 * tp / (2 * tp + fp + fn), tn, fp, fn, tp])


# --- 7E  |  مراجعة الركنات الإضافية ---
# مرجع بصري منفصل للركنات المضافة. ما نخلطش نتائجه مع الاختبار المسمّى الأصلي.

OUT = Path('report/extension')
METHODS = ['cnn32', 'classical', 'mobile32', 'yolo']

def save(name, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def geometry():
    canvas = np.zeros((720, 1280, 3), np.uint8)
    base = read_layout('slots/pucpr.json', canvas)
    full = read_layout('slots/pucpr_extended.json', canvas)
    assert full[:100] == base and [s['id'] for s in full] == list(range(1, 303))
    extra = full[100:]
    for s in extra:
        p = np.int32(s['polygon'])
        assert s['extension'] and p.shape == (4, 2) and cv2.isContourConvex(p)
        assert (p >= 0).all() and (p < [1280, 720]).all()
    roi, (x, y) = crop_to_area(canvas, [slot_box(s) for s in base])
    h, w = roi.shape[:2]
    assert (x, y, w, h) == (16, 160, 1152, 432)
    visible = [s for s in extra if all((x <= u < x + w and y <= v < y + h for u, v in s['polygon']))]
    assert len(visible) == 28
    return (canvas, roi, extra, visible)

def predict_frames():
    canvas, roi, extra, visible = geometry()
    with (OUT / 'visual_labels.csv').open(encoding='utf-8-sig', newline='') as f:
        refs = list(csv.DictReader(f))
    expected = {(r['set'], r['file'], int(r['id'])): r for r in refs}
    assert len(expected) == len(refs)
    rows = []
    for split, folder, slots, count in [('check', OUT / 'frames', visible, 15), ('design', Path('data/own_samples'), extra, 3)]:
        files = sorted(folder.glob('pucpr_*.jpg'))
        assert len(files) == count
        for path in files:
            image = cv2.imread(str(path))
            if split == 'check':
                assert image.shape == roi.shape
                canvas.fill(0)
                roi[:] = image
                frame = canvas
            else:
                assert image.shape == canvas.shape
                frame = image
            predictions = {m: predictor(m)(frame, slots) for m in METHODS}
            for s in slots:
                row = expected.pop((split, path.name, s['id'])).copy()
                assert row['occupied'] in ('0', '1', '') and row['zone'] == s['zone']
                for model in METHODS:
                    pred = predictions[model][s['id']]
                    assert pred in ('empty', 'occupied')
                    row[model] = int(pred == 'occupied')
                rows.append(row)
            print('Processed', split, path.name, flush=True)
    assert not expected
    save('predictions.csv', rows)
    return rows

def score(rows):
    results = []
    for split in ('check', 'design'):
        part = [r for r in rows if r['set'] == split]
        subsets = [('all', part)]
        for field in ('zone', 'file'):
            subsets += [(name, [r for r in part if r[field] == name]) for name in sorted(set((r[field] for r in part)))]
        for name, group in subsets:
            valid = [r for r in group if r['occupied'] != '']
            n = len(valid)
            for m in METHODS:
                tn, fp, fn, tp = [sum((int(r['occupied']) == a and int(r[m]) == b for r in valid)) for a in range(2) for b in range(2)]
                assert tn + fp + fn + tp == n
                result = dict(set=split, subset=name, model=m, n=n, excluded=len(group) - n, correct=tn + tp, accuracy=round((tn + tp) / n, 6) if n else '', F1=round(2 * tp / (2 * tp + fp + fn), 6) if 2 * tp + fp + fn else '', TN=tn, FP=fp, FN=fn, TP=tp)
                results.append(result)
                if name == 'all':
                    print(result)
    save('results.csv', results)

def check_extension():
    cv2.setNumThreads(2)
    score(predict_frames())


# --- 7F  |  عرض الأخطاء ومراجعتها حسب المنطقة ---

def make_review():
    """Create the detailed visual-review page."""
    root = Path('report/extension')
    layout = json.loads(Path('slots/pucpr_extended.json').read_text())['slots']
    models = dict(cnn32='CNN 32', mobile32='MobileNetV2 0.5', classical='HOG + SVM', yolo='YOLOv8n')
    photos = {}
    data = {}
    for r in csv.DictReader((root / 'predictions.csv').open()):
        name = r['file']
        if name not in photos:
            folder = root / 'frames' if r['set'] == 'check' else Path('data/own_samples')
            photos[name] = 'data:image/jpeg;base64,' + base64.b64encode((folder / name).read_bytes()).decode('ascii')
        data.setdefault(r['set'], {}).setdefault(name, []).append([int(r['id']), None if not r['occupied'] else int(r['occupied'])] + [int(r[m]) for m in models])
    zones = {s['id']: [s['zone'], s['polygon']] for s in layout if s.get('extension')}
    html = """<!DOCTYPE html><html lang="ar" dir="rtl"><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>مراجعة الركنات الإضافية | PUCPR</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1250px;padding:24px 4%;background:#0b1927;color:#f0f6fb;font:16px/1.7 Tahoma,Arial,sans-serif}
h1{font-size:clamp(23px,3vw,36px);margin:.2em 0}small{color:#68e1c9;font-weight:700;letter-spacing:2px}p{color:#c4d4e4;margin:.6em 0}h2{font-size:20px;margin:18px 0 6px}
nav,section,header{display:flex;gap:12px;align-items:center;flex-wrap:wrap}header{justify-content:space-between}
select,button{border-radius:8px;border:1px solid #44647d;padding:8px;background:#172c40;color:white;font:inherit;max-width:100%;cursor:pointer}button:hover{border-color:#60dfcb}
section{margin:18px 0}section>div{min-width:132px;flex:1;padding:14px 18px;border-radius:12px;background:#162d43;color:#b9d5e8}
b{font-size:26px;display:block;color:white;font-variant-numeric:tabular-nums}
#agree{color:#7aecd4}#miss{color:#ff9486}#false{color:#ffcc66}
figure{margin:16px 0 0;position:relative;direction:ltr}img,svg{width:100%;display:block;border-radius:8px}svg{position:absolute;top:0;left:0;height:100%}polygon{cursor:pointer}polygon:hover{stroke:white;stroke-width:4}
table{width:100%;border-collapse:collapse;white-space:nowrap}th,td{text-align:right;border-bottom:1px solid #284159;padding:8px}th{color:#8edccf}
aside{color:#d9e4ef;background:#142b3d;border-right:4px solid #76ddd0;padding:11px 16px;border-radius:5px;margin:10px 0}label{display:flex;align-items:center;gap:5px}input{accent-color:#64d0b9}
</style>
<header><div><small dir="ltr">PUCPR &nbsp; / &nbsp; SMART PARKING</small>
<h1>مراجعة الركنات الإضافية</h1></div><nav>
<select aria-label="مجموعة الصور" id="split"><option value="check">صور الاختبار المنفصلة</option><option value="design">صور رسم الخريطة</option></select>
<select id="model" dir="ltr" aria-label="الموديل"></select></nav></header>
<p id="scope"></p><p>المرجع هنا مراجعة بصرية بالذكاء الاصطناعي، وتحتاج تأكيدًا بشريًا. لا تتوفر تسميات أصلية من PKLot للركنات المضافة في ملفات الفريق. استُبعدت الحالات غير الواضحة من حساب النسب.</p>
<section>
<div>نسبة الاتفاق<b id="agree" dir="ltr"></b></div>
<div>صحيح من إجمالي المراجَع<b id="right" dir="ltr"></b></div>
<div>مشغولة ظهرت فاضية<b id="miss"></b></div>
<div>فاضية ظهرت مشغولة<b id="false"></b></div>
<div>حالات غير واضحة<b id="skip"></b></div>
</section>
<h2>مكان الخطأ في كل صورة</h2>
<nav><select aria-label="الصورة" dir="ltr" id="frame"></select><button id="next">الصورة التالية</button><label><input type="checkbox" id="only">الأخطاء فقط</label><label><input type="checkbox" id="raw">إخفاء الحدود</label></nav>
<figure><img id="image" alt="صورة الجراج من الداتا الأصلية"><svg id="overlay" xmlns="http://www.w3.org/2000/svg"></svg></figure>
<p><span style="color:#70edc9">● اتفاق</span> &nbsp; <span style="color:#ff928a">● مشغولة ظهرت فاضية</span> &nbsp; <span style="color:#ffd264">● فاضية ظهرت مشغولة</span> &nbsp; <span style="color:#c8c6ff">● مستبعدة</span> &nbsp; اضغط على أي ركنة محددة لمعرفة التفاصيل.</p>
<aside id="inspect" aria-live="polite"></aside>
<h2>النتائج حسب المنطقة في كل صور المجموعة</h2>
<div style="overflow:auto"><table><thead><tr><th>المنطقة</th><th>الحالات</th><th>الاتفاق</th><th>مشغولة ظهرت فاضية</th><th>فاضية ظهرت مشغولة</th><th>مستبعدة</th></tr></thead><tbody id="rows"></tbody></table></div>
<p>الصور المتقاربة زمنيًا تشترك في نفس زاوية التصوير. النسب تخص الموديل والمناطق المختارة فقط. تكرار صورة نفس الركنة لا يعني اختبار ركنة جديدة.</p>
<script>
const [models,data,zones,photos]=DATA;
const el=id=>document.getElementById(id), split=el('split'), model=el('model'), frame=el('frame'), svg=el('overlay');
for(const [m,t] of Object.entries(models))model.add(new Option(t,m));
const pct=(a,b)=>b?(100*a/b).toFixed(2)+'%':'—';
const state=x=>x===null?'غير واضحة':x?'مشغولة':'فاضية';
function kind(row){
 const actual=row[1],pred=row[model.selectedIndex+2];
 return actual===null?3:actual===pred?0:actual===1?1:2;
}
function stats(rows){
 const n=[0,0,0,0];
 for(const r of rows)n[kind(r)]++;
 return [rows.length-n[3],...n];
}
function update(){
 const group=data[split.value], check=split.value==='check';
 el('scope').textContent=check?'١٥ صورة مقصوصة من ثلاثة أيام مختلفة. تظهر ٢٨ ركنة جديدة بالكامل في كل صورة، منها ٢١ على اليسار و٧ في الصف السفلي. باقي الركنات المضافة خارج نطاق هذا الاختبار.':'٣ صور كاملة استُخدمت في رسم الخريطة واختيار طريقة القص. تشمل المراجعة الركنات الـ٢٠٢ المضافة. النسب هنا وصفية، والصورتان الممطرة والغائمة فيهما عدد قليل جدًا من السيارات.';
 const all=Object.values(group).flat(),[total,ok,fn,fp,skip]=stats(all);
 el('agree').textContent=pct(ok,total);el('right').textContent=ok+' / '+total;
 el('miss').textContent=fn;el('false').textContent=fp;el('skip').textContent=skip;
 el('rows').replaceChildren();
 for(const z of new Set(all.map(r=>zones[r[0]][0]))){
  const [n,c,a,b,d]=stats(all.filter(r=>zones[r[0]][0]===z)), tr=el('rows').insertRow();
  for(const v of [z,n,pct(c,n),a,b,d])tr.insertCell().textContent=v;
 }
 frame.replaceChildren();
 const sorted=Object.keys(group).sort((a,b)=>{const errors=k=>stats(group[k]).slice(2,4).reduce((u,v)=>u+v);return errors(b)-errors(a)});
 for(const name of sorted){
  const [n,c]=stats(group[name]);
  frame.add(new Option(name.slice(6,-4).replaceAll('_',' ')+'  ('+(n-c)+')',name));
 }
 draw();
}
function draw(){
 const name=frame.value, check=split.value==='check', slots=data[split.value][name];
 const [n,c,fn,fp,skip]=stats(slots);
 el('inspect').textContent='في الصورة دي اتفق الموديل مع المراجعة في '+c+' من '+n+' حالة. عدد الأخطاء '+(fn+fp)+'، والمستبعد '+skip+'. الصور مرتبة من الأكثر أخطاءً للأقل.';
 el('image').src=photos[name]; svg.replaceChildren();
 svg.setAttribute('viewBox',check?'16 160 1152 432':'0 0 1280 720');
 if(el('raw').checked)return;
 for(const row of slots){
  const status=kind(row), id=row[0], [zone,poly]=zones[id];
  if(el('only').checked&&![1,2].includes(status))continue;
  const p=document.createElementNS(svg.namespaceURI,'polygon'), color=['#00faac','#ff313e','#ffbb00','#bcb8ff'][status];
  p.setAttribute('points',poly.map(pair=>pair.join(',')).join(' '));p.setAttribute('fill',color);
  p.setAttribute('fill-opacity',status===0?'.05':'.24');p.setAttribute('stroke',color);
  p.setAttribute('stroke-width',status===0?'1.6':'3');
  p.onclick=()=>{el('inspect').textContent='الركنة رقم '+id+'  /  '+zone+'  —  المراجعة البصرية حسبت الركنة '+state(row[1])+'، والموديل صنّفها '+state(row[model.selectedIndex+2])+'.'};
  svg.appendChild(p);
 }
}
model.onchange=split.onchange=update;frame.onchange=el('only').onchange=el('raw').onchange=draw;
el('next').onclick=()=>{frame.selectedIndex=(frame.selectedIndex+1)%frame.options.length;draw()};
update();
</script></html>"""
    Path('PUCPR_Review.html').write_text(html.replace('=DATA;', '=' + json.dumps([models, data, zones, photos], separators=(',', ':')) + ';'), encoding='utf-8')

# endregion


# region SHARED_UI   |   الواجهة المشتركة للفريق
# الليدر مسؤول عن ربط الأجزاء. كل فرد يشرح إزاي شغله بيظهر في الواجهة.

# --- UI-A  |  واجهة التشغيل المشتركة وربط أجزاء الفريق ---
# الواجهة مشتركة للتيم. الفرد ١ يشرح الربط من Viewer.start لحد Viewer.render، وكل فرد يشرح الدوال اللي بتطلع نتيجته.

BG = '#09182a'
BAR = '#142b40'
MINT = '#6ee7c3'
WHITE = '#f3f7fc'

class Viewer:

    def __init__(self, window):
        self.root = window
        window.title('Smart Parking   /   Full scene')
        window.geometry(f'{min(1300, window.winfo_screenwidth() - 55)}x{min(880, window.winfo_screenheight() - 95)}')
        window.configure(bg=BG)
        self.worker = ThreadPoolExecutor(1)
        self.ids = tk.BooleanVar(master=window, value=False)
        self.comparison = None
        self.comparison_window = None
        window.minsize(min(930, window.winfo_screenwidth()-50), 520)
        self.photos = samples()
        self.busy = False
        self.editing = False
        self.output = None
        self.map = None
        self.controls = []

        def panel():
            w = tk.Frame(window, bg=BG)
            w.pack(pady=4, fill='x', padx=14)
            return w
        self.panel = panel

        def button(box, text, action, primary=False, register=True):
            obj = tk.Button(box, text=text, command=action, font=('Segoe UI', 10, 'bold'), bg=MINT if primary else BAR, fg=BG if primary else WHITE, activebackground='#3884a4', activeforeground=WHITE, padx=8, pady=5, relief='flat', cursor='hand2', bd=0)
            obj.pack(side='left', padx=3)
            if register:
                self.controls.append(obj)
            return obj

        def combo(box, items, width, action, stretch=False):
            c = ttk.Combobox(box, values=items, state='readonly', width=width, font=('Segoe UI', 10))
            c.pack(side='left', padx=4, ipady=3, expand=stretch, fill='x' if stretch else 'none')
            c.current(0)
            c.bind('<<ComboboxSelected>>', lambda e: action())
            self.controls.append(c)
            return c

        def label(box, text, color=WHITE, size=10):
            return tk.Label(box, text=text, bg=BG, fg=color, font=('Segoe UI', size, 'bold'))
        top = panel()
        label(top, 'Smart Parking', WHITE, 18).pack(side='left')
        label(top, '   /   FULL SCENE', MINT).pack(side='left')
        self.note = label(top, '', '#b5cbdf')
        self.note.pack(side='right')
        bar = panel()
        self.filter = combo(bar, ['All photos', 'Full frames', 'Full test', 'Test crops', 'PUCPR', 'UFPR04', 'UFPR05', 'Cloudy', 'Rainy', 'Sunny'], 12, self.filter_photos)
        button(bar, '<', lambda: self.step(-1))
        self.scene = combo(bar, [''], 28, self.select, True)
        button(bar, '>', lambda: self.step(1))
        button(bar, 'Open photo', self.open_photo)
        button(bar, 'Reset', self.reset)
        button(bar, 'Fit', self.fit)
        self.export_button = button(bar, 'Save PNG', self.export)
        mode = panel()
        self.method = combo(mode, list(LIVE_MODELS), 15, self.change_method)
        button(mode, 'Analyze', self.start, True)
        button(mode, 'Compare all', lambda: self.start(compare=True))
        self.view = combo(mode, ['Combined', 'Vehicles', 'Spaces', 'Original'], 11, self.render)
        toggle = tk.Checkbutton(mode, text='Space IDs', variable=self.ids, command=self.render,
                                font=('Segoe UI', 10, 'bold'), fg=WHITE, bg=BG, selectcolor=BAR,
                                activeforeground=MINT, activebackground=BG, cursor='hand2')
        toggle.pack(side='left', padx=4)
        self.controls.append(toggle)
        button(mode, 'Edit spaces', self.edit)
        button(mode, 'Load map', self.load_map)
        button(mode, 'Save map', self.save_map)
        summary = panel()
        self.stat = label(summary, '', MINT, 11)
        self.stat.pack(side='left', padx=5)
        self.timer = label(summary, '', '#bed2e4', 10)
        self.timer.pack(side='right', padx=5)

        self.editor = tk.Frame(window, bg=BG)
        for title, cmd in [('Add line suggestions', self.adopt), ('Undo', self.undo), ('Clear', self.clear), ('Apply & analyze', self.apply), ('Cancel', self.cancel)]:
            button(self.editor, title, cmd, title == 'Apply & analyze', False)
        self.hint = label(self.editor, '', MINT)
        self.hint.pack(side='left')
        foot = panel()
        foot.pack_forget()
        foot.pack(side='bottom', fill='x', padx=14, pady=6)
        for text, color in [('Free', '#69ec88'), ('Occupied', '#ff8686'), ('Vehicle', '#52d8ff')]:
            label(foot, '● ' + text + '   ', color, 9).pack(side='left')
        label(foot, 'Unknown = no outline', '#b4cce0', 9).pack(side='left')
        label(foot, 'Wheel to zoom  •  Drag to pan', '#a4bed1', 9).pack(side='right')
        self.message = label(window, '', '#c7dbef', 10)
        self.message.pack(side='bottom', pady=2)
        self.canvas = tk.Canvas(window, bg='#06121e', highlightthickness=0)
        self.canvas.pack(expand=True, fill='both', padx=16, pady=3)
        self.canvas.bind('<Configure>', lambda e: self.fit())
        self.canvas.bind('<MouseWheel>', self.wheel)
        self.canvas.bind('<Button-1>', self.click)
        self.canvas.bind('<B1-Motion>', self.pan)
        self.canvas.bind('<Button-3>', self.remove)
        self.canvas.bind('<Motion>', self.hover)
        self.image = None
        self.zoom = 1
        self.filter_photos('ufpr04_sunny_2012-12-07_17-12-25.jpg')
        window.protocol('WM_DELETE_WINDOW', self.close)

    def close(self):
        self.worker.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()

    def filter_photos(self, initial=None):
        which = self.filter.get().lower()
        groups = {'all photos': {'own_samples','gallery','full_test'}, 'full frames': {'own_samples','full_test'},
                  'full test': {'full_test'}, 'test crops': {'gallery'}}
        self.visible = [p for p in self.photos if (p.parent.name in groups[which] if which in groups else which in p.name.lower())]
        if not self.visible:
            self.filter.current(0)
            self.visible = self.photos
        names = [p.name for p in self.visible]
        self.scene.configure(values=names)
        self.scene.current(names.index(initial) if initial in names else 0)
        self.select()

    def step(self, n):
        i = self.scene.current()
        self.scene.current(((i + n) if i >= 0 else (0 if n > 0 else -1)) % len(self.visible))
        self.select()

    def select(self):
        path = self.visible[self.scene.current()]
        self.open(path, True)

    def open_photo(self):
        chosen = filedialog.askopenfilename(filetypes=[('Photos', '*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff')])
        if chosen:
            self.open(Path(chosen), False)

    def open(self, path, bundled):
        try:
            frame = read_image(path)
        except Exception as e:
            messagebox.showerror('Cannot open photo', str(e))
            return
        self.path = path
        self.scene.set(path.name)
        self.frame = frame
        self.custom = None
        self.map = None
        key = sample_key(path)
        if key and key in KEYS:
            candidate = layout(key)
            if candidate['image_size'] == list(frame.shape[1::-1]):
                self.map = candidate
        self.reset()

    def change_method(self):
        self.view.current(0)
        self.reset()

    def forget_comparison(self):
        if self.comparison_window is not None and self.comparison_window.winfo_exists():
            self.comparison_window.destroy()
        self.comparison_window = None
        self.comparison = None

    def reset(self):
        if self.busy or self.editing:
            return
        self.forget_comparison()
        self.output = None
        self.ids.set(False)
        self.view.current(0)
        self.note.config(text='Ready   /   '+ self.method.get())
        self.zoom, self.tx, self.ty = 1, 0, 0
        self.render()

    def enable(self, on):
        for c in self.controls:
            c.configure(state=('readonly' if isinstance(c, ttk.Combobox) else 'normal') if on else 'disabled')

    def start(self, compare=False):
        if self.busy or self.editing:
            return
        self.forget_comparison()
        self.output = None
        self.view.current(0)
        self.render()
        self.busy = True
        self.enable(False)
        title = self.method.get()
        self.note.config(text='Comparing all models...' if compare else 'Analyzing image...')
        self.message.config(text='Reading camera layout and running the models. First run may take longer.')
        if compare:
            job = self.worker.submit(time_comparison, self.frame, self.path, self.custom)
        else:
            job = self.worker.submit(analyze_frame, self.frame, self.path, self.custom, LIVE_MODELS[title])
        def finish():
            if not job.done():
                self.root.after(50, finish)
                return
            self.busy = False
            self.enable(True)
            try:
                if compare:
                    self.comparison, self.map = job.result()
                    self.select_result(title)
                    self.show_comparison()
                else:
                    self.frame, self.output, self.map = job.result()
                    self.note.config(text='Analysis complete   /   ' + title + '   /   ' + self.output['layout'])
                    self.render()
            except Exception as exc:
                self.output = None
                self.render()
                self.note.config(text='Analysis failed')
                if '--check' in sys.argv:
                    print(exc)
                else:
                    messagebox.showerror('Analysis', str(exc))
            if '--check' in sys.argv:
                self.passed = job.exception() is None and self.output is not None and len(self.output['slots']) == 43
                self.close()
        finish()

    def select_result(self, title):
        if not self.comparison or self.editing or self.busy:
            return
        self.output = self.comparison[title]
        self.method.set(title)
        self.view.set('Combined')
        self.note.config(text='Compared   /   ' + title + '   /   ' + self.output['layout'])
        self.render()

    def show_comparison(self):
        win = self.comparison_window = tk.Toplevel(self.root)
        win.title('Same image and map   /   Five models')
        win.configure(bg=BG)
        win.resizable(False, False)
        def cell(text, row, col, fg=WHITE, span=1):
            label = tk.Label(win, text=text, font=('Segoe UI',10,'bold'), bg=BG, fg=fg)
            label.grid(row=row, column=col, columnspan=span, padx=10, pady=7)
        cell(self.path.name, 0, 0, MINT, 7)
        for j, label in enumerate(['Show result','Free','Occupied','Unknown','Total','Occ. rate','Time']):
            cell(label,1,j,'#a6c5df')
        for i, (name, r) in enumerate(self.comparison.items(), 2):
            tk.Button(win,text=name,command=lambda key=name: self.select_result(key), font=('Segoe UI',10,'bold'),
                      relief='flat',bg=BAR,fg=MINT,cursor='hand2').grid(row=i,column=0,sticky='ew',padx=9,pady=3)
            c = counts(r)
            for j, v in enumerate([c['free'],c['busy'],c['review'],len(r['slots']),rate_text(r),f"{r['seconds']:.3f} s"],1):
                cell(str(v),i,j)
        cell('Rate = occupied / decided spaces. Single runs exclude model loading. Times vary.',7,0,'#a6c5df',7)
        win.transient(self.root)

    def render(self):
        if self.editing:
            return
        r = self.output
        self.output_image = self.frame.copy()
        self.timer.config(text='')
        self.stat.config(text='Ready to analyze')
        self.description = 'Select a model and press Analyze, or compare all five on this photo.'
        if r is not None:
            has_detector = r['method'] in ('hybrid', 'yolo')
            views = ['Combined','Vehicles','Spaces','Original'] if has_detector else ['Spaces','Original']
            if self.view.get() not in views:
                self.view.set(views[0])
            self.view.configure(values=views)
            self.output_image = draw(self.frame, r, self.view.get(), self.ids.get())
            self.timer.config(text=f"Processing time   {r['seconds']:.3f} s")
            if r['slots']:
                stat = 'Free {free}     Occupied {busy}     Unknown {review}'.format(**counts(r))
                self.stat.config(text=stat+f"     Total {len(r['slots'])}     Occupancy {rate_text(r)}")
                self.description = (f"{len(r['boxes'])} vehicle detections   /   " if has_detector else '') + 'Occupancy uses decided spaces only. Hover over a space to inspect it.'
            else:
                self.stat.config(text=f"Vehicles  {len(r['boxes'])}     Occupancy N/A" if has_detector else 'No map   /   Occupancy N/A')
                self.description = 'Map required. Edit spaces or load a map for this camera before counting spaces.'
        else:
            self.view.configure(values=['Combined','Vehicles','Spaces','Original'])
            self.view.current(0)
        self.export_button.configure(state='normal' if r is not None else 'disabled')
        self.message.config(text=self.description)
        self.image = Image.fromarray(cv2.cvtColor(self.output_image, cv2.COLOR_BGR2RGB))
        self.paint()

    def fit(self):
        self.zoom = 1
        self.tx = self.ty = 0
        self.paint()

    def paint(self):
        if self.image is None:
            return
        c = self.canvas
        W, H = (max(1, c.winfo_width()), max(1, c.winfo_height()))
        w, h = self.image.size
        self.scale = max(0.0001, min(W / w, H / h) * self.zoom)
        self.tx = float(np.clip(self.tx, -max(0, (w * self.scale - W) / 2), max(0, (w * self.scale - W) / 2)))
        self.ty = float(np.clip(self.ty, -max(0, (h * self.scale - H) / 2), max(0, (h * self.scale - H) / 2)))
        self.x = (W - w * self.scale) / 2 + self.tx
        self.y = (H - h * self.scale) / 2 + self.ty
        rect = (max(0, int(-self.x / self.scale)), max(0, int(-self.y / self.scale)), min(w, int((W - self.x) / self.scale) + 1), min(h, int((H - self.y) / self.scale) + 1))
        crop = self.image.crop(rect)
        size = tuple((max(1, round(z * self.scale)) for z in crop.size))
        self.tkimage = ImageTk.PhotoImage(crop.resize(size, Image.Resampling.BILINEAR))
        c.delete('all')
        c.create_image(self.x + rect[0] * self.scale, self.y + rect[1] * self.scale, anchor='nw', image=self.tkimage)
        if self.editing:
            for slot in self.draft['slots']:
                c.create_polygon(*[v for x, y in slot['polygon'] for v in (self.x + x * self.scale, self.y + y * self.scale)], outline='#54ffda', width=2, fill='')
            for a, b in self.points:
                x, y = (self.x + a * self.scale, self.y + b * self.scale)
                c.create_oval(x - 4, y - 4, x + 4, y + 4, fill='orange')
            self.hint.config(text=f"  {len(self.draft['slots'])} spaces   /   {len(self.points)} of 4 corners")

    def pos(self, e):
        return (round((e.x - self.x) / self.scale), round((e.y - self.y) / self.scale))

    def wheel(self, e):
        target = max(1, min(7, self.zoom * (1.22 if e.delta > 0 else 1 / 1.22)))
        factor = target / self.zoom
        self.tx = self.tx * factor + (1 - factor) * (e.x - self.canvas.winfo_width() / 2)
        self.ty = self.ty * factor + (1 - factor) * (e.y - self.canvas.winfo_height() / 2)
        self.zoom = target
        self.paint()

    def hover(self, e):
        if self.busy or self.editing or self.output is None:
            return
        pos = self.pos(e)
        if self.view.get() in ('Combined', 'Spaces'):
            for s in self.output['slots']:
                if cv2.pointPolygonTest(np.float32(s['polygon']), pos, False) >= 0:
                    status = {'busy':'Occupied', 'free':'Free', 'review':'Unknown'}[s['status']]
                    info = [f"Space {s['id']}", status]
                    for key, tag in [('cnn','CNN'),('mobile','MobileNetV2')]:
                        if key in s:
                            info.append(f'{tag} {s[key]:.1%}')
                    if s.get('box') is not None:
                        info.append(f"YOLO {self.output['boxes'][s['box']][4]:.1%}")
                    if s.get('center_confirmed'):
                        info.append('Center check passed')
                    self.message.config(text='    /    '.join(info))

                    return
        self.message.config(text=self.description)

    def pan(self, e):
        if not self.editing and hasattr(self, 'drag'):
            x, y, dx, dy = self.drag
            self.tx, self.ty = (dx + e.x - x, dy + e.y - y)
            self.paint()

    def click(self, e):
        self.drag = (e.x, e.y, self.tx, self.ty)
        if not self.editing:
            return
        x, y = self.pos(e)
        if not (0 <= x < self.image.width and 0 <= y < self.image.height):
            return
        self.points.append((x, y))
        self.paint()
        if len(self.points) == 4:
            n = simpledialog.askinteger('Divide row', 'Number of spaces along the first edge', minvalue=1, maxvalue=80, initialvalue=1)
            try:
                if n:
                    self.append(row_polygons(self.points, n))
            except ValueError as exc:
                messagebox.showwarning('Corners', str(exc))
            self.points = []
            self.paint()

    def edit(self):
        self.enable(False)
        self.editing = True
        self.draft = copy.deepcopy(self.custom or self.map or dict(image_size=list(self.image.size), slots=[]))
        self.history = []
        self.points = []
        self.editor.pack(before=self.canvas, padx=12, pady=3)
        self.message.config(text='Click four corners in order. First edge spans the whole row. Right-click removes a space.')
        self.image = Image.fromarray(cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB))
        self.fit()

    def append(self, polys):
        if not polys:
            return
        prev = self.draft['slots']
        start = max([s['id'] for s in prev] + [0]) + 1
        more = [dict(id=start + k, polygon=p, added=True) for k, p in enumerate(polys) if p not in [s['polygon'] for s in prev]]
        if more:
            self.history.append(prev)
            self.draft['slots'] = prev + more
        self.paint()

    def adopt(self):
        hints = (self.output or {}).get('suggestions', [])
        if not hints:
            messagebox.showinfo('Painted lines', 'No new line candidates. Click four corners to add a row.')
        else:
            self.append(hints)

    def remove(self, e):
        if not self.editing:
            return
        old = self.draft['slots']
        for s in reversed(old):
            if cv2.pointPolygonTest(np.float32(s['polygon']), self.pos(e), False) >= 0:
                self.history.append(old)
                self.draft['slots'] = [t for t in old if t is not s]
                self.paint()
                break

    def undo(self):
        if self.points:
            self.points.pop()
        elif self.history:
            self.draft['slots'] = self.history.pop()
        self.paint()

    def clear(self):
        self.history.append(self.draft['slots'])
        self.draft['slots'] = []
        self.points = []
        self.paint()

    def cancel(self):
        self.editing = False
        self.editor.pack_forget()
        self.enable(True)
        self.render()

    def apply(self):
        if not self.draft['slots'] or self.points:
            messagebox.showinfo('Map', 'Finish a row or undo any incomplete points first.')
            return
        self.custom = self.map = self.draft
        self.cancel()
        self.view.current(0)
        self.start()

    def save_map(self):
        if not self.map or not self.map['slots']:
            messagebox.showinfo('Map', 'Use Edit spaces to mark at least one row first.')
            return
        name = filedialog.asksaveasfilename(defaultextension='.json', filetypes=[('Camera map', '*.json')])
        if name:
            Path(name).write_text(json.dumps(self.map, indent=2))

    def load_map(self):
        name = filedialog.askopenfilename(filetypes=[('Camera map', '*.json')])
        if name:
            try:
                self.custom = validate(json.loads(Path(name).read_text(encoding='utf-8-sig')), self.frame)
                self.map = self.custom
                self.view.current(0)
                self.start()
            except Exception as e:
                messagebox.showerror('Map error', str(e))

    def export(self):
        if self.output is None:
            return
        name = filedialog.asksaveasfilename(defaultextension='.png', filetypes=[('PNG image', '*.png')])
        if name:
            cv2.imencode('.png', self.output_image)[1].tofile(name)

def open_viewer():
    cv2.setNumThreads(4)
    torch.set_num_threads(2)
    root = tk.Tk()
    if '--check' in sys.argv:
        root.withdraw()
    viewer = Viewer(root)
    if '--check' in sys.argv:
        assert viewer.output is None and viewer.export_button.cget('state') == 'disabled'
        viewer.edit()
        viewer.clear()
        viewer.undo()
        viewer.cancel()
        root.after(50, viewer.start)
    root.mainloop()
    if '--check' in sys.argv:
        assert viewer.passed

# --- UI-B  |  واجهة المقارنة القديمة ---

classic_samples = sorted((PHOTOS / 'own_samples').glob('*.jpg'))
classic_methods = {'CNN 32': 'cnn32', 'HOG + SVM': 'classical', 'MobileNetV2 0.5': 'mobile32', 'YOLOv8n (ONNX)': 'yolo'}

def analyze_classic(path, camera, method, extended=True):
    frame = cv2.imdecode(np.fromfile(path, np.uint8), 1)
    if frame is None:
        raise ValueError('Cannot open image')
    layout = demo_layout(path, frame, 'slots/' + camera + '.json', extended)
    return process_frame(frame, layout, classic_methods[method])

def open_classic():
    root = tk.Tk()
    if '--check' in sys.argv:
        root.withdraw()
    root.title('Smart Parking | PKLot')
    navy = '#0c1b2c'
    root.configure(bg=navy)
    root.geometry('1080x750')

    def label(text, size, color):
        obj = tk.Label(root, text=text, font=('Segoe UI', size, 'bold'), bg=navy, fg=color)
        obj.pack(pady=6)
        return obj
    label('Smart Parking   /   Occupancy detection', 18, 'white')
    bar = ttk.Frame(root, padding=8)
    bar.pack()
    paths = {p.stem: p for p in classic_samples}

    def menu(values, width):
        c = ttk.Combobox(bar, values=list(values), state='readonly', width=width)
        c.pack(side='left', padx=4)
        c.current(0)
        return c
    scene = menu(paths, 35)
    scene.current(2)
    camera = menu(['pucpr', 'ufpr04', 'ufpr05'], 9)
    model = menu(classic_methods, 29)
    settings = ttk.Frame(root, padding=(8, 3))
    settings.pack(pady=(5, 0))
    extended = tk.BooleanVar(value=True)
    switch = ttk.Checkbutton(settings, text='Extended PUCPR (302 spaces)', variable=extended, command=lambda: reset())
    switch.pack(side='left', padx=5)
    detail = ttk.Label(settings, text='')
    detail.pack(side='left', padx=6)

    def update_map_label():
        active = camera.get() == 'pucpr'
        switch.config(state='normal' if active else 'disabled')
        if active:
            msg = '100 original + 202 additional' if extended.get() else 'Original study map (100)'
        else:
            msg = 'Original camera map'
        detail.config(text=msg)
    status = label('Choose a frame and its matching camera', 14, '#65e5bf')
    preview = label('', 10, 'white')
    label('Green = available     /     Red = occupied     /     Predictions only', 10, '#b0c8de')
    pool = ThreadPoolExecutor(1)
    output = []

    def show(frame):
        im = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        im.thumbnail((min(root.winfo_screenwidth() - 80, 990), max(250, min(500, root.winfo_screenheight() - 335))))
        preview.photo = ImageTk.PhotoImage(im)
        preview.config(image=preview.photo)

    def change(event=None):
        p = paths[scene.get()]
        prefix = p.stem.split('_')[0].lower()
        if prefix in camera['values']:
            camera.set(prefix)
        update_map_label()
        output.clear()
        save.config(state='disabled')
        f = cv2.imdecode(np.fromfile(p, np.uint8), 1)
        if f is not None:
            show(f)
        else:
            preview.config(image='')
        status.config(text='Confirm the camera layout, then click Analyze')

    def browse():
        s = filedialog.askopenfilename(filetypes=[('Full parking frame', '*.jpg *.jpeg *.png')])
        if s:
            paths[s] = Path(s)
            scene.config(values=list(paths))
            scene.set(s)
            change()

    def export():
        s = filedialog.asksaveasfilename(defaultextension='.png', filetypes=[('PNG', '*.png')])
        if s:
            cv2.imencode('.png', output[0])[1].tofile(s)

    def start():
        for c in bar.winfo_children():
            c.config(state='disabled')
        status.config(text='Analyzing parking spaces...')
        switch.config(state='disabled')
        detail.config(text='Please wait')
        task = pool.submit(analyze_classic, paths[scene.get()], camera.get(), model.get(), extended.get())

        def finish():
            if not task.done():
                root.after(80, finish)
                return
            for c in bar.winfo_children():
                c.config(state='readonly' if isinstance(c, ttk.Combobox) else 'normal')
            update_map_label()
            try:
                frame, r = task.result()
                show(frame)
                output[:] = [frame]
                if 'added' in r:
                    detail.config(text='Available    Original {original[empty]} / 100     Added {added[empty]} / 202'.format(**r))
                status.config(text='Available  {empty}      /      Occupied  {occupied}      /      Total  {total}'.format(**r))
            except Exception as exc:
                status.config(text='Check the frame and camera')
                save.config(state='disabled')
                if '--check' in sys.argv:
                    print(exc)
                else:
                    messagebox.showerror('Analysis failed', str(exc))
            if '--check' in sys.argv:
                root.destroy()
        finish()
    for title, func in [('Open', browse), ('Analyze', start), ('Save PNG', export)]:
        save = ttk.Button(bar, text=title, command=func)
        save.pack(side='left', padx=2)
    for c in (scene, camera, model):
        c.bind('<<ComboboxSelected>>', change if c == scene else lambda e: reset())

    def reset():
        keep = camera.get()
        change()
        camera.set(keep)
        update_map_label()
    change()
    if '--check' in sys.argv:
        root.after(50, start)
    root.mainloop()
    pool.shutdown()
    if '--check' in sys.argv:
        assert output

# endregion


# region Shared entry point
def main():
    """Run exactly one command. Importing the file does not start a training job."""
    if not (ROOT / "slots/wide").is_dir():
        raise SystemExit("Place this file in the extracted Full Scene Project folder, "
                         "beside data, models, slots and report. Use --team for the code index.")
    command = "gui"
    if len(sys.argv) > 1 and sys.argv[1] != "--check":
        command = sys.argv.pop(1)
    tools = {
        "gui": open_viewer, "photo": photo_command, "classic": open_classic,
        "classic-photo": classic_photo, "audit": audit_dataset,
        "benchmark": run_benchmark, "evaluate": evaluate_full_scene,
        "gallery-build": gallery_command, "gallery-html": make_gallery,
        "classic-build": rebuild, "classic-html": make_classic,
        "check-extension": check_extension, "review-html": make_review,
        "compare": compare_validation, "train-hog": train_hog,
    }
    archives = {
        "regroup": regroup_dataset, "augment": augmentation_study,
        "train-cnn": train_cnn, "train-mobile": train_mobile,
        "test-original": test_original_models, "score-yolo": evaluate_yolo_validation,
        "audit-crops": audit_crops,
    }
    if command in archives:
        if len(sys.argv) != 2:
            raise SystemExit(f"Usage: python Smart_Parking_Team.py {command} ARCHIVE.zip")
        archive = Path(sys.argv[1]).resolve()
        if not archive.is_file():
            raise FileNotFoundError(archive)
        os.chdir(ROOT)
        archives[command](archive)
    elif command in tools:
        if command not in ("photo", "gui"):
            os.chdir(ROOT)
        tools[command]()
    else:
        usage()
        raise SystemExit(f"Unknown command: {command}")


if __name__ == "__main__":
    main()
# endregion
