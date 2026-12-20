import { Router, Response } from 'express';
import { z } from 'zod';
import { TrainingExperimentModel } from '../models/TrainingExperiment';
import { AuthenticatedRequest, requireAuth } from '../middleware/auth';
import { mlClient } from '../services/mlClient';

const router = Router();

const startSchema = z.object({
  modelKey: z.enum(['yolov12_dualattn', 'rtdetr_swindconv', 'baseline_convfpn']),
  datasetPath: z.string().default('datasets/shrimp_pl'),
  epochs: z.number().int().min(1).max(500).default(10),
  batchSize: z.number().int().min(1).max(64).default(4),
  imgSize: z.number().int().min(128).max(1280).default(640),
  learningRate: z.number().gt(0).lt(1).default(0.001),
  seed: z.number().int().default(42),
});

router.get('/', requireAuth, async (_req, res, next) => {
  try {
    const experiments = await TrainingExperimentModel.find().sort({ createdAt: -1 }).limit(50).lean();
    res.json({ experiments });
  } catch (err) {
    next(err);
  }
});

router.post('/start', requireAuth, async (req: AuthenticatedRequest, res: Response, next) => {
  try {
    const parsed = startSchema.parse(req.body);
    const { data } = await mlClient.post('/training/start', {
      model_key: parsed.modelKey,
      dataset_path: parsed.datasetPath,
      epochs: parsed.epochs,
      batch_size: parsed.batchSize,
      img_size: parsed.imgSize,
      learning_rate: parsed.learningRate,
      seed: parsed.seed,
    });

    const doc = await TrainingExperimentModel.create({
      experimentId: data.experiment_id,
      userId: req.user!.userId,
      modelKey: parsed.modelKey,
      datasetPath: data.dataset_path || parsed.datasetPath,
      hyperparameters: {
        epochs: parsed.epochs,
        batchSize: parsed.batchSize,
        imgSize: parsed.imgSize,
        learningRate: parsed.learningRate,
        seed: parsed.seed,
      },
      status: data.status,
      currentEpoch: data.current_epoch || 0,
      totalEpochs: data.total_epochs || parsed.epochs,
      lossHistory: data.loss_history || [],
      bestLoss: data.best_loss ?? null,
      bestCheckpoint: data.best_checkpoint ?? null,
      hardware: data.hardware || {},
      error: data.error ?? null,
      durationSeconds: data.duration_seconds || 0,
    });

    res.status(data.status === 'failed' ? 400 : 202).json(doc);
  } catch (err) {
    next(err);
  }
});

router.get('/:id', requireAuth, async (req, res, next) => {
  try {
    const expId = req.params.id;
    let doc = await TrainingExperimentModel.findOne({ experimentId: expId });
    try {
      const { data } = await mlClient.get(`/training/${expId}`);
      if (doc) {
        doc.status = data.status;
        doc.currentEpoch = data.current_epoch || 0;
        doc.lossHistory = data.loss_history || [];
        doc.bestLoss = data.best_loss ?? null;
        doc.bestCheckpoint = data.best_checkpoint ?? null;
        doc.durationSeconds = data.duration_seconds || 0;
        doc.error = data.error ?? null;
        await doc.save();
      } else {
        res.json(data);
        return;
      }
    } catch {
      if (!doc) {
        res.status(404).json({ error: 'Training experiment not found.' });
        return;
      }
    }
    res.json(doc);
  } catch (err) {
    next(err);
  }
});

router.get('/:id/logs', requireAuth, async (req, res, next) => {
  try {
    const { data } = await mlClient.get(`/training/${req.params.id}/logs`);
    res.json(data);
  } catch (err) {
    next(err);
  }
});

router.post('/:id/stop', requireAuth, async (req, res, next) => {
  try {
    const { data } = await mlClient.post(`/training/${req.params.id}/stop`);
    await TrainingExperimentModel.findOneAndUpdate(
      { experimentId: req.params.id },
      { status: 'stopped' }
    );
    res.json(data);
  } catch (err) {
    next(err);
  }
});

router.post('/:id/resume', requireAuth, async (req: AuthenticatedRequest, res: Response, next) => {
  try {
    const { data } = await mlClient.post(`/training/${req.params.id}/resume`);
    res.status(202).json(data);
  } catch (err) {
    next(err);
  }
});

export default router;
