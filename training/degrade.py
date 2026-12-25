"""Image wear for computer-rendered lines, in four strengths, made with albumentations."""

import albumentations as A
import cv2
import numpy as np

EDGE = cv2.BORDER_REPLICATE


def light():
    return [
        A.Rotate(limit=1, border_mode=EDGE, p=0.3),
        A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
        A.ImageCompression(quality_range=(75, 98), p=0.3),
    ]


def medium():
    return [
        A.Perspective(scale=(0.01, 0.04), keep_size=True, p=0.3),
        A.Rotate(limit=3, border_mode=EDGE, p=0.4),
        A.GridDistortion(num_steps=5, distort_limit=0.2, p=0.15),
        A.RandomBrightnessContrast(brightness_limit=(-0.2, 0.2), contrast_limit=(-0.2, 0.2), p=0.6),
        A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=10, val_shift_limit=10, p=0.15),
        A.GaussNoise(std_range=(0.01, 0.06), p=0.3),
        A.OneOf([A.Blur(blur_limit=(3, 5)), A.MotionBlur(blur_limit=5)], p=0.15),
        A.ImageCompression(quality_range=(50, 95), p=0.4),
        A.OneOf([A.Downscale(scale_range=(0.5, 0.85))], p=0.2),
    ]


def heavy():
    return [
        A.Perspective(scale=(0.02, 0.06), keep_size=True, p=0.5),
        A.Rotate(limit=5, border_mode=EDGE, p=0.5),
        A.OpticalDistortion(distort_limit=0.05, p=0.2),
        A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.25),
        A.RandomBrightnessContrast(brightness_limit=(-0.3, 0.3), contrast_limit=(-0.3, 0.3), p=0.7),
        A.RandomShadow(p=0.15),
        A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=15, val_shift_limit=15, p=0.20),
        A.GaussNoise(std_range=(0.02, 0.12), p=0.4),
        A.ISONoise(p=0.2),
        A.OneOf([A.Blur(blur_limit=(3, 7)), A.MotionBlur(blur_limit=7), A.GaussianBlur(blur_limit=(3, 7))], p=0.25),
        A.ImageCompression(quality_range=(30, 90), p=0.5),
        A.OneOf([A.Downscale(scale_range=(0.35, 0.75))], p=0.3),
    ]


def screen():
    """For game-dialogue lines: no bending or rotation, as text on a screen is straight."""
    return [
        A.RandomBrightnessContrast(brightness_limit=(-0.2, 0.2), contrast_limit=(-0.2, 0.2), p=0.6),
        A.HueSaturationValue(hue_shift_limit=5, sat_shift_limit=10, val_shift_limit=10, p=0.15),
        A.GaussNoise(std_range=(0.01, 0.06), p=0.3),
        A.OneOf([A.Blur(blur_limit=(3, 5)), A.MotionBlur(blur_limit=5)], p=0.15),
        A.ImageCompression(quality_range=(50, 95), p=0.4),
        A.Downscale(scale_range=(0.6, 0.9), p=0.2),
    ]


LEVELS = {"none": list, "light": light, "medium": medium, "heavy": heavy, "screen": screen}


def degrade(img, level):
    seed = int(np.random.randint(0, 2**31 - 1))
    return A.Compose(LEVELS[level](), seed=seed)(image=img)["image"]
