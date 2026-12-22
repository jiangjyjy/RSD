"""Folders used by the real-data pipeline.

RSD_ROOT     this repository (splits, annotations, results, job queue); default: the parent of this folder
RSD_SCRATCH  large files (raw downloads, resampled volumes, checkpoints); default: RSD_ROOT/scratch
"""
import os

RSD_ROOT = os.environ.get("RSD_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace("\\", "/")
RSD_SCRATCH = os.environ.get("RSD_SCRATCH", RSD_ROOT + "/scratch").replace("\\", "/")
