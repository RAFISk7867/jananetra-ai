import express, { Request, Response } from 'express';
import cors from 'cors';
import helmet from 'helmet';
import rateLimit from 'express-rate-limit';
import path from 'path';
import fs from 'fs';
import { env } from './config/env';
import { connectMongo } from './config/db';
import { mlClient } from './services/mlClient';
import { errorHandler } from './middleware/errorHandler';
import { DatasetModel } from './models/Dataset';
import { ModelRecordModel } from './models/ModelRecord';

import authRoutes from './routes/auth';
import datasetsRoutes from './routes/datasets';
import modelsRoutes from './routes/models';
import trainingRoutes from './routes/training';
import detectionRoutes from './routes/detection';
import explainabilityRoutes from './routes/explainability';
import reportsRoutes from './routes/reports';
import dashboardRoutes from './routes/dashboard';

const app = express();

app.use(helmet({ crossOriginResourcePolicy: { policy: 'cross-origin' } }));
app.use(
  cors({
    origin: env.corsOrigin.split(',').map((o) => o.trim()),
    credentials: true,
  })
);
app.use(express.json({ limit: '2mb' }));
app.use(express.urlencoded({ extended: true, limit: '2mb' }));

const limiter = rateLimit({
  windowMs: 60 * 1000,
  max: 180,
  standardHeaders: true,
  legacyHeaders: false,
});
app.use('/api', limiter);

// Safe static media endpoints with strict path-traversal protection
function serveSafeMedia(baseDir: string) {
  return (req: Request, res: Response): void => {
    const raw = String(req.params.filename || '');
    const safeName = path.basename(raw);
    if (!safeName || safeName !== raw || safeName.startsWith('.')) {
      res.status(400).json({ error: 'Invalid filename.' });
      return;
    }
    const resolved = path.resolve(baseDir, safeName);
    if (!resolved.startsWith(path.resolve(baseDir)) || !fs.existsSync(resolved)) {
      res.status(404).json({ error: 'Media asset not found.' });
      return;
    }
    res.sendFile(resolved);
  };
}

app.get('/media/uploads/:filename', serveSafeMedia(env.uploadsDir));
app.get('/media/results/:filename', serveSafeMedia(env.resultsDir));

app.get('/api/health', async (_req, res) => {
  let mlStatus: Record<string, unknown> = { status: 'unreachable' };
  try {
    const { data } = await mlClient.get('/health', { timeout: 3000 });
    mlStatus = data;
  } catch {
    mlStatus = { status: 'unreachable', url: env.mlServiceUrl };
  }
  res.json({
    status: 'healthy',
    service: 'jananetra-node-backend',
    environment: env.nodeEnv,
    mlService: mlStatus,
    timestamp: new Date().toISOString(),
  });
});

app.use('/api/auth', authRoutes);
app.use('/api/datasets', datasetsRoutes);
app.use('/api/models', modelsRoutes);
app.use('/api/training', trainingRoutes);
app.use('/api/detection', detectionRoutes);
app.use('/api/explainability', explainabilityRoutes);
app.use('/api/reports', reportsRoutes);
app.use('/api/dashboard', dashboardRoutes);

app.use(errorHandler);

async function seedCatalogMetadata(): Promise<void> {
  // Seeds factual dataset candidates and architecture catalog entries ONLY — ZERO fake metrics or fake counts.
  await DatasetModel.findOneAndUpdate(
    { name: 'PL-Detection (Primary)' },
    {
      $setOnInsert: {
        sourceUrl: 'https://universe.roboflow.com/saijaswanthbehara/pl-detection-gktye/dataset/1',
        version: '1',
        license: 'CC BY 4.0 (verify README.roboflow.txt after download)',
        imageCount: 0,
        labelCount: 0,
        classNames: ['shrimp'],
        splitCounts: {},
        annotationFormat: 'YOLO',
        status: 'not_downloaded',
      },
    },
    { upsert: true }
  );

  await DatasetModel.findOneAndUpdate(
    { name: 'PL-Detection (Secondary — Teramina)' },
    {
      $setOnInsert: {
        sourceUrl: 'https://universe.roboflow.com/teramina/pl-detection/dataset/1',
        version: '1',
        license: 'MIT License (verify README.roboflow.txt after download)',
        imageCount: 0,
        labelCount: 0,
        classNames: ['shrimp'],
        splitCounts: {},
        annotationFormat: 'YOLO',
        status: 'not_downloaded',
      },
    },
    { upsert: true }
  );

  const catalog = [
    {
      modelKey: 'yolov12_dualattn',
      displayName: 'YOLOv12-DualAttn',
      architectureFamily: 'Single-Stage Anchor-Free Attention Detector',
      checkpointPath: 'models/checkpoints/yolov12_dualattn.pt',
      eigencamTargetLayer: 'neck.p3_out',
      limitations: [
        'Requires a trained checkpoint trained on a verified YOLO shrimp dataset.',
        'Severe occlusion and overlapping larvae may degrade precision.',
      ],
    },
    {
      modelKey: 'rtdetr_swindconv',
      displayName: 'RT-DETR-SwinDConv',
      architectureFamily: 'Real-Time Detection Transformer',
      checkpointPath: 'models/checkpoints/rtdetr_swindconv.pt',
      eigencamTargetLayer: 'encoder.ccff_p3',
      limitations: [
        'Higher memory footprint than CNN-only detectors.',
        'CPU inference latency is significantly slower than CUDA GPU inference.',
      ],
    },
    {
      modelKey: 'baseline_convfpn',
      displayName: 'Baseline Conv-FPN',
      architectureFamily: 'Standard Anchor-Free CNN-FPN Baseline',
      checkpointPath: 'models/checkpoints/baseline_convfpn.pt',
      eigencamTargetLayer: 'fpn.p3_out',
      limitations: [
        'No dual attention or transformer self-attention modules.',
        'Intended strictly as a fair baseline reference for ablation comparisons.',
      ],
    },
  ];

  for (const item of catalog) {
    await ModelRecordModel.findOneAndUpdate(
      { modelKey: item.modelKey },
      { $setOnInsert: { ...item, trainingStatus: 'awaiting_weights' } },
      { upsert: true }
    );
  }
}

async function bootstrap(): Promise<void> {
  await connectMongo();
  await seedCatalogMetadata();
  app.listen(env.port, () => {
    console.log(`[server] Jananetra AI Express backend listening on http://127.0.0.1:${env.port}`);
  });
}

bootstrap().catch((err) => {
  console.error('[server:fatal]', err);
  process.exit(1);
});

export default app;
