import { Router } from 'express';
import { z } from 'zod';
import { DatasetModel } from '../models/Dataset';
import { mlClient } from '../services/mlClient';
import { requireAuth } from '../middleware/auth';

const router = Router();

router.get('/', async (_req, res, next) => {
  try {
    const datasets = await DatasetModel.find().sort({ createdAt: -1 }).lean();
    res.json({ datasets });
  } catch (err) {
    next(err);
  }
});

router.get('/:id', async (req, res, next) => {
  try {
    const ds = await DatasetModel.findById(req.params.id).lean();
    if (!ds) {
      res.status(404).json({ error: 'Dataset not found.' });
      return;
    }
    res.json(ds);
  } catch (err) {
    next(err);
  }
});

router.post('/inspect', requireAuth, async (req, res, next) => {
  try {
    const schema = z.object({
      datasetPath: z.string().default('datasets/shrimp_pl'),
      validateLabels: z.boolean().default(false),
    });
    const parsed = schema.parse(req.body || {});
    const { data } = await mlClient.post('/dataset/inspect', {
      dataset_path: parsed.datasetPath,
      validate_labels: parsed.validateLabels,
    });

    const splitCounts: Record<string, number> = {};
    if (data.splits && typeof data.splits === 'object') {
      for (const [k, v] of Object.entries(data.splits as Record<string, { image_count?: number }>)) {
        splitCounts[k] = Number(v?.image_count || 0);
      }
    }

    await DatasetModel.findOneAndUpdate(
      { name: 'PL-Detection (Primary)' },
      {
        imageCount: Number(data.total_images || 0),
        labelCount: Number(data.total_labels || 0),
        classNames: Array.isArray(data.class_names) && data.class_names.length ? data.class_names : ['shrimp'],
        splitCounts,
        status: data.status || 'dataset_missing',
        validationReport: data,
      },
      { upsert: true, new: true }
    );

    res.json(data);
  } catch (err) {
    next(err);
  }
});

export default router;
