import { Router, Response } from 'express';
import { AnalysisModel } from '../models/Analysis';
import { ModelRecordModel } from '../models/ModelRecord';
import { TrainingExperimentModel } from '../models/TrainingExperiment';
import { DatasetModel } from '../models/Dataset';
import { AuthenticatedRequest, requireAuth } from '../middleware/auth';

const router = Router();

router.get('/stats', requireAuth, async (req: AuthenticatedRequest, res: Response, next) => {
  try {
    const userId = req.user!.userId;
    const [totalAnalyses, completedAnalyses, recentCounts, models, experiments, datasets] = await Promise.all([
      AnalysisModel.countDocuments({ userId }),
      AnalysisModel.countDocuments({ userId, status: 'completed' }),
      AnalysisModel.find({ userId, status: 'completed' }).sort({ createdAt: -1 }).limit(30).lean(),
      ModelRecordModel.find().lean(),
      TrainingExperimentModel.countDocuments(),
      DatasetModel.find().lean(),
    ]);

    const totalDetectedShrimp = recentCounts.reduce((acc, a) => acc + (a.detectionCount || 0), 0);
    const readyModels = models.filter((m) => m.trainingStatus === 'ready').length;

    res.json({
      totalAnalyses,
      completedAnalyses,
      totalDetectedShrimp,
      modelsTotal: models.length,
      modelsReady: readyModels,
      trainingExperiments: experiments,
      datasets: datasets.map((d) => ({
        name: d.name,
        status: d.status,
        imageCount: d.imageCount,
        classNames: d.classNames,
      })),
    });
  } catch (err) {
    next(err);
  }
});

router.get('/recent', requireAuth, async (req: AuthenticatedRequest, res: Response, next) => {
  try {
    const items = await AnalysisModel.find({ userId: req.user!.userId })
      .sort({ createdAt: -1 })
      .limit(10)
      .lean();
    res.json({
      items: items.map((item) => ({
        ...item,
        originalUrl: `/media/uploads/${item.originalFilename}`,
        annotatedUrl: item.annotatedFilename ? `/media/results/${item.annotatedFilename}` : null,
      })),
    });
  } catch (err) {
    next(err);
  }
});

export default router;
