import tensorflow as tf
import numpy as np
import os
import xml.etree.ElementTree as ET
from pathlib import Path

# ── class registry ─────────────────────────────────────────────────────────────
CLASS_NAMES = ['fire', 'smoke']          # detection classes (index 0, 1)
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}

# ── Pascal VOC XML parser ───────────────────────────────────────────────────────
def parse_voc_xml(xml_path):
    """Parse a Pascal VOC XML file.

    Returns
    -------
    boxes   : list of [xmin, ymin, xmax, ymax]  (normalised 0-1)
    classes : list of int  (0=fire, 1=smoke)
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    size  = root.find('size')
    width  = int(size.find('width').text)
    height = int(size.find('height').text)

    boxes, classes = [], []
    for obj in root.findall('object'):
        name = obj.find('name').text.strip().lower()
        if name not in CLASS_TO_IDX:
            continue
        bb  = obj.find('bndbox')
        xmin = float(bb.find('xmin').text) / width
        ymin = float(bb.find('ymin').text) / height
        xmax = float(bb.find('xmax').text) / width
        ymax = float(bb.find('ymax').text) / height
        boxes.append([xmin, ymin, xmax, ymax])
        classes.append(CLASS_TO_IDX[name])

    return boxes, classes


# ── classification dataset ──────────────────────────────────────────────────────
def _load_cls_sample(img_path, xml_path, image_size):
    """Returns (image float32, label float32 [background, fire, smoke])."""
    raw = tf.io.read_file(img_path)
    img = tf.image.decode_jpeg(raw, channels=3)
    img = tf.image.resize(img, image_size)
    img = tf.cast(img, tf.float32)

    label = [0.0, 0.0, 0.0]          # [background, fire, smoke]
    if os.path.exists(xml_path):
        boxes, classes = parse_voc_xml(xml_path)
        if classes:
            for c in classes:
                label[c + 1] = 1.0   # fire→idx1, smoke→idx2
        else:
            label[0] = 1.0
    else:
        label[0] = 1.0

    return img, np.array(label, dtype=np.float32)


def build_classification_dataset(split, data_path, image_size, batch):
    """tf.data pipeline for the classification model."""
    img_dir = Path(data_path) / split / 'images'
    ann_dir = Path(data_path) / split / 'annotations'
    img_paths = sorted(list(img_dir.glob('*.jpg')) + list(img_dir.glob('*.png')))

    def generator():
        for p in img_paths:
            xml = str(ann_dir / (p.stem + '.xml'))
            img, label = _load_cls_sample(str(p), xml, image_size)
            yield img, label

    ds = tf.data.Dataset.from_generator(
        generator,
        output_signature=(
            tf.TensorSpec(shape=(*image_size, 3), dtype=tf.float32),
            tf.TensorSpec(shape=(3,),             dtype=tf.float32),
        )
    )
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


# ── anchor generation ───────────────────────────────────────────────────────────
def generate_anchors(feature_map_sizes, anchor_scales, anchor_ratios):
    """Return anchors as (cx, cy, w, h) normalised to [0, 1].

    Shape: (total_anchors, 4)
    """
    anchors = []
    for fmap_size, scale in zip(feature_map_sizes, anchor_scales):
        step = 1.0 / fmap_size
        for i in range(fmap_size):
            for j in range(fmap_size):
                cx = (j + 0.5) * step
                cy = (i + 0.5) * step
                for ratio in anchor_ratios:
                    anchors.append([cx, cy, scale * np.sqrt(ratio),
                                             scale / np.sqrt(ratio)])
    return np.array(anchors, dtype=np.float32)


# ── SSD target encoding ─────────────────────────────────────────────────────────
def _iou(anchors, boxes_cxcywh):
    """IoU between anchors (N,4) and GT boxes (M,4), both in cx cy w h."""
    def to_xyxy(b):
        return b[:, 0]-b[:, 2]/2, b[:, 1]-b[:, 3]/2, \
               b[:, 0]+b[:, 2]/2, b[:, 1]+b[:, 3]/2

    ax1, ay1, ax2, ay2 = to_xyxy(anchors)
    bx1, by1, bx2, by2 = to_xyxy(boxes_cxcywh)

    ix1 = np.maximum(ax1[:, None], bx1[None, :])
    iy1 = np.maximum(ay1[:, None], by1[None, :])
    ix2 = np.minimum(ax2[:, None], bx2[None, :])
    iy2 = np.minimum(ay2[:, None], by2[None, :])

    inter = np.maximum(0, ix2-ix1) * np.maximum(0, iy2-iy1)
    union = (anchors[:, 2]*anchors[:, 3])[:, None] + \
            (boxes_cxcywh[:, 2]*boxes_cxcywh[:, 3])[None, :] - inter
    return inter / (union + 1e-6)


def _encode_offsets(gt, anchors):
    """Encode GT boxes as SSD offsets."""
    tx = (gt[:, 0] - anchors[:, 0]) / anchors[:, 2]
    ty = (gt[:, 1] - anchors[:, 1]) / anchors[:, 3]
    tw = np.log(gt[:, 2] / (anchors[:, 2] + 1e-6) + 1e-6)
    th = np.log(gt[:, 3] / (anchors[:, 3] + 1e-6) + 1e-6)
    return np.stack([tx, ty, tw, th], axis=1)


def build_ssd_targets(boxes_xyxy, classes, anchors, iou_threshold=0.5):
    """Match GT boxes to anchors.

    Parameters
    ----------
    boxes_xyxy : list of [xmin, ymin, xmax, ymax]  (normalised)
    classes    : list of int  (0=fire, 1=smoke)
    anchors    : (N, 4) cx cy w h

    Returns
    -------
    cls_targets : (N,)   int32  — 0 = background
    box_targets : (N, 4) float32
    """
    N = len(anchors)
    cls_targets = np.zeros(N, dtype=np.int32)
    box_targets = np.zeros((N, 4), dtype=np.float32)

    if not boxes_xyxy:
        return cls_targets, box_targets

    b = np.array(boxes_xyxy, dtype=np.float32)
    cx = (b[:, 0] + b[:, 2]) / 2
    cy = (b[:, 1] + b[:, 3]) / 2
    w  =  b[:, 2] - b[:, 0]
    h  =  b[:, 3] - b[:, 1]
    boxes_cxcywh = np.stack([cx, cy, w, h], axis=1)

    iou_mat   = _iou(anchors, boxes_cxcywh)          # (N, M)
    best_gt   = np.argmax(iou_mat, axis=1)            # (N,)
    best_iou  = iou_mat[np.arange(N), best_gt]

    pos = best_iou >= iou_threshold
    cls_arr = np.array(classes, dtype=np.int32)
    cls_targets[pos] = cls_arr[best_gt[pos]] + 1      # 1=fire, 2=smoke; 0=bg

    if pos.any():
        box_targets[pos] = _encode_offsets(
            boxes_cxcywh[best_gt[pos]], anchors[pos]
        )

    return cls_targets, box_targets


# ── detection dataset ───────────────────────────────────────────────────────────
def build_detection_dataset(split, data_path, anchors, image_size, batch):
    """tf.data pipeline for the SSD detection model."""
    img_dir = Path(data_path) / split / 'images'
    ann_dir = Path(data_path) / split / 'annotations'
    img_paths = sorted(list(img_dir.glob('*.jpg')) + list(img_dir.glob('*.png')))
    N = len(anchors)

    def generator():
        for p in img_paths:
            xml = str(ann_dir / (p.stem + '.xml'))

            raw = tf.io.read_file(str(p))
            img = tf.image.decode_jpeg(raw, channels=3)
            img = tf.image.resize(img, image_size)
            img = tf.cast(img, tf.float32).numpy()

            boxes, classes = [], []
            if os.path.exists(xml):
                boxes, classes = parse_voc_xml(xml)

            cls_tgt, box_tgt = build_ssd_targets(boxes, classes, anchors)
            yield img, (cls_tgt, box_tgt)

    ds = tf.data.Dataset.from_generator(
        generator,
        output_signature=(
            tf.TensorSpec(shape=(*image_size, 3), dtype=tf.float32),
            (tf.TensorSpec(shape=(N,),    dtype=tf.int32),
             tf.TensorSpec(shape=(N, 4),  dtype=tf.float32)),
        )
    )
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)
