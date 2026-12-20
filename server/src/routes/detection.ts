import { Router, Response } from 'express';
import axios from 'axios';
import crypto from 'crypto';
import fs from 'fs';
import { AnalysisModel } from '../models/Analysis';
import { AuthenticatedRequest, requireAuth } from '../middleware/auth';
import { uploadImage, uploadVideo } from '../middleware/upload';
import { mlClient } from '../services/mlClient';

const router = Router();

router.post('/image', requireAuth, uploadImage.single('image'), async (req: AuthenticatedRequest, res: Response, next) => {
  try {
    if (!req.file) {
      res.status(400).json({ error: 'Image file is required under field name "image".' });
      return;
    }
    const modelKey = String(req.body.model_key || req.body.modelKey || 'yolov12_dualattn');
    const confThreshold = Math.min(0.95, Math.max(0.05, Number(req.body.conf_threshold || req.body.confThreshold || 0.35)));
    const smallObjectTiling = String(req.body.small_object_tiling ?? 'true') !== 'false';
    const analysisId = `AN-${crypto.randomBytes(5).toString('hex').toUpperCase()}`;

    try {
      const { data } = await mlClient.post('/inference/image', {
        image_path: req.file.path,
        model_key: modelKey,
        conf_threshold: confThreshold,
        small_object_tiling: smallObjectTiling,
      });

      const doc = await AnalysisModel.create({
        analysisId,
        userId: req.user!.userId,
        mediaType: 'image',
        originalFilename: req.file.filename,
        originalPath: req.file.path,
        annotatedFilename: data.annotated_filename,
        annotatedPath: data.annotated_path,
        modelKey,
        detectionCount: data.shrimp_count,
        detections: data.detections,
        confThreshold,
        inferenceTimeMs: data.inference_time_ms,
        status: 'completed',
      });

      res.status(201).json({
        ...doc.toObject(),
        originalUrl: `/media/uploads/${req.file.filename}`,
        annotatedUrl: `/media/results/${data.annotated_filename}`,
      });
    } catch (err) {
      if (axios.isAxiosError(err) && err.response?.status === 409) {
        const detail = err.response.data?.detail || {};
        const doc = await AnalysisModel.create({
          analysisId,
          userId: req.user!.userId,
          mediaType: 'image',
          originalFilename: req.file.filename,
          originalPath: req.file.path,
          modelKey,
          detectionCount: null,
          detections: [],
          confThreshold,
          inferenceTimeMs: null,
          status: 'checkpoint_unavailable',
          notes: detail.message || 'Trained model checkpoint is not loaded on disk.',
        });
        res.status(409).json({
          status: 'checkpoint_unavailable',
          message: detail.message || 'Trained model checkpoint is unavailable.',
          analysis: {
            ...doc.toObject(),
            originalUrl: `/media/uploads/${req.file.filename}`,
          },
        });
        return;
      }
      throw err;
    }
  } catch (err) {
    next(err);
  }
});

router.post('/video', requireAuth, uploadVideo.single('video'), async (req: AuthenticatedRequest, res: Response, next) => {
  try {
    if (!req.file) {
      res.status(400).json({ error: 'Video file is required under field name "video".' });
      return;
    }
    const modelKey = String(req.body.model_key || req.body.modelKey || 'yolov12_dualattn');
    const confThreshold = Math.min(0.95, Math.max(0.05, Number(req.body.conf_threshold || req.body.confThreshold || 0.35)));
    try {
      const { data } = await mlClient.post('/inference/video', {
        video_path: req.file.path,
        model_key: modelKey,
        conf_threshold: confThreshold,
      });
      res.json({
        ...data,
        annotatedVideoUrl: `/media/results/${data.annotated_video_filename}`,
      });
    } catch (err) {
      if (axios.isAxiosError(err) && err.response?.status === 409) {
        res.status(409).json(err.response.data?.detail || { status: 'checkpoint_unavailable' });
        return;
      }
      throw err;
    }
  } catch (err) {
    next(err);
  }
});

router.get('/history', requireAuth, async (req: AuthenticatedRequest, res: Response, next) => {
  try {
    const page = Math.max(1, Number(req.query.page || 1));
    const limit = Math.min(50, Math.max(1, Number(req.query.limit || 20)));
    const modelFilter = req.query.modelKey ? { modelKey: String(req.query.modelKey) } : {};
    const statusFilter = req.query.status ? { status: String(req.query.status) } : {};
    const query = { userId: req.user!.userId, ...modelFilter, ...statusFilter };

    const [items, total] = await Promise.all([
      AnalysisModel.find(query)
        .sort({ createdAt: -1 })
        .skip((page - 1) * limit)
        .limit(limit)
        .lean(),
      AnalysisModel.countDocuments(query),
    ]);

    const enriched = items.map((item) => ({
      ...item,
      originalUrl: `/media/uploads/${item.originalFilename}`,
      annotatedUrl: item.annotatedFilename ? `/media/results/${item.annotatedFilename}` : null,
    }));

    res.json({ items: enriched, total, page, limit, totalPages: Math.ceil(total / limit) });
  } catch (err) {
    next(err);
  }
});

router.get('/:id', requireAuth, async (req: AuthenticatedRequest, res: Response, next) => {
  try {
    const doc = await AnalysisModel.findOne({
      analysisId: req.params.id,
      userId: req.user!.userId,
    }).lean();
    if (!doc) {
      res.status(404).json({ error: 'Analysis record not found.' });
      return;
    }
    res.json({
      ...doc,
      originalUrl: `/media/uploads/${doc.originalFilename}`,
      annotatedUrl: doc.annotatedFilename ? `/media/results/${doc.annotatedFilename}` : null,
    });
  } catch (err) {
    next(err);
  }
});

router.delete('/:id', requireAuth, async (req: AuthenticatedRequest, res: Response, next) => {
  try {
    const doc = await AnalysisModel.findOneAndDelete({
      analysisId: req.params.id,
      userId: req.user!.userId,
    });
    if (!doc) {
      res.status(404).json({ error: 'Analysis record not found.' });
      return;
    }
    if (doc.originalPath && fs.existsSync(doc.originalPath)) {
      fs.unlinkSync(doc.originalPath);
    }
    if (doc.annotatedPath && fs.existsSync(doc.annotatedPath)) {
      fs.unlinkSync(doc.annotatedPath);
    }
    res.json({ status: 'deleted', analysisId: doc.analysisId });
  } catch (err) {
    next(err);
  }
});

export default router;
