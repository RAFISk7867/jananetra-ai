import { Router } from 'express';
import fs from 'fs';
import path from 'path';
import { env } from '../config/env';
import { ModelRecordModel } from '../models/ModelRecord';
import { mlClient } from '../services/mlClient';

const router = Router();

function loadRealEvalMetrics(modelKey: string) {
  const evalFile = path.join(env.resultsDir, `eval_${modelKey}.json`);
  if (!fs.existsSync(evalFile)) return null;
  try {
    const raw = JSON.parse(fs.readFileSync(evalFile, 'utf-8'));
    return {
      precision: typeof raw.precision === 'number' ? raw.precision : null,
      recall: typeof raw.recall === 'number' ? raw.recall : null,
      f1: typeof raw.f1_score === 'number' ? raw.f1_score : null,
      map50: typeof raw.map_50 === 'number' ? raw.map_50 : null,
      map50_95: typeof raw.map_50_95 === 'number' ? raw.map_50_95 : null,
      mae: typeof raw.mae === 'number' ? raw.mae : null,
      rmse: typeof raw.rmse === 'number' ? raw.rmse : null,
      fps: typeof raw.fps === 'number' ? raw.fps : null,
    };
  } catch {
    return null;
  }
}

async function syncModelsFromMlService(): Promise<void> {
  try {
    const { data } = await mlClient.get('/models');
    if (Array.isArray(data.models)) {
      for (const m of data.models) {
        const realMetrics = loadRealEvalMetrics(m.model_key);
        const updatePayload: Record<string, unknown> = {
          displayName: m.display_name,
          architectureFamily: m.architecture_family,
          checkpointPath: m.checkpoint_path,
          trainingStatus: m.weights_loaded ? 'ready' : 'awaiting_weights',
          parameterCount: Number(m.parameter_count || 0),
          eigencamTargetLayer: m.eigencam_target_layer || '',
        };
        if (realMetrics) {
          updatePayload.metrics = realMetrics;
        }
        await ModelRecordModel.findOneAndUpdate(
          { modelKey: m.model_key },
          updatePayload,
          { upsert: true }
        );
      }
    }
  } catch {
    // Even if ML service is offline, keep persisted MongoDB records synced with real eval JSONs if present.
    for (const key of ['baseline_convfpn', 'yolov12_dualattn', 'rtdetr_swindconv']) {
      const realMetrics = loadRealEvalMetrics(key);
      if (realMetrics) {
        await ModelRecordModel.findOneAndUpdate(
          { modelKey: key },
          { metrics: realMetrics }
        );
      }
    }
  }
}

router.get('/', async (_req, res, next) => {
  try {
    await syncModelsFromMlService();
    const models = await ModelRecordModel.find().sort({ modelKey: 1 }).lean();
    res.json({ models });
  } catch (err) {
    next(err);
  }
});

router.get('/compare', async (_req, res, next) => {
  try {
    await syncModelsFromMlService();
    const models = await ModelRecordModel.find().sort({ modelKey: 1 }).lean();
    res.json({
      models,
      note: 'Null metrics indicate that genuine evaluation against a validated test split has not been completed yet.',
    });
  } catch (err) {
    next(err);
  }
});

router.get('/:id', async (req, res, next) => {
  try {
    const model =
      (await ModelRecordModel.findOne({ modelKey: req.params.id }).lean()) ||
      (req.params.id.match(/^[0-9a-fA-F]{24}$/) ? await ModelRecordModel.findById(req.params.id).lean() : null);
    if (!model) {
      res.status(404).json({ error: 'Model not found.' });
      return;
    }
    res.json(model);
  } catch (err) {
    next(err);
  }
});

router.get('/:id/metrics', async (req, res, next) => {
  try {
    const model =
      (await ModelRecordModel.findOne({ modelKey: req.params.id }).lean()) ||
      (req.params.id.match(/^[0-9a-fA-F]{24}$/) ? await ModelRecordModel.findById(req.params.id).lean() : null);
    if (!model) {
      res.status(404).json({ error: 'Model not found.' });
      return;
    }
    res.json({
      modelKey: model.modelKey,
      displayName: model.displayName,
      trainingStatus: model.trainingStatus,
      metrics: model.metrics,
      evaluated: model.metrics.map50 !== null,
    });
  } catch (err) {
    next(err);
  }
});

export default router;
