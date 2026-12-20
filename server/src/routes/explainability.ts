import { Router, Response } from 'express';
import axios from 'axios';
import { AnalysisModel } from '../models/Analysis';
import { AuthenticatedRequest, requireAuth } from '../middleware/auth';
import { mlClient } from '../services/mlClient';

const router = Router();

router.post('/generate', requireAuth, async (req: AuthenticatedRequest, res: Response, next) => {
  try {
    const analysisId = String(req.body.analysisId || req.body.analysis_id || '');
    const modelKey = String(req.body.modelKey || req.body.model_key || 'yolov12_dualattn');
    const doc = await AnalysisModel.findOne({ analysisId, userId: req.user!.userId });
    if (!doc) {
      res.status(404).json({ error: 'Analysis record not found.' });
      return;
    }
    try {
      const { data } = await mlClient.post('/explainability/generate', {
        image_path: doc.originalPath,
        model_key: modelKey,
      });
      res.json({
        ...data,
        heatmapUrl: `/media/results/${data.heatmap_filename}`,
        overlayUrl: `/media/results/${data.overlay_filename}`,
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

export default router;
