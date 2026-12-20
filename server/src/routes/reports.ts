import { Router, Response } from 'express';
import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import PDFDocument from 'pdfkit';
import { z } from 'zod';
import { AnalysisModel } from '../models/Analysis';
import { ReportModel } from '../models/Report';
import { AuthenticatedRequest, requireAuth } from '../middleware/auth';
import { env } from '../config/env';

const router = Router();

if (!fs.existsSync(env.reportsDir)) {
  fs.mkdirSync(env.reportsDir, { recursive: true });
}

router.get('/', requireAuth, async (req: AuthenticatedRequest, res: Response, next) => {
  try {
    const reports = await ReportModel.find({ userId: req.user!.userId }).sort({ createdAt: -1 }).lean();
    res.json({ reports });
  } catch (err) {
    next(err);
  }
});

router.post('/generate', requireAuth, async (req: AuthenticatedRequest, res: Response, next) => {
  try {
    const schema = z.object({
      analysisId: z.string().min(1),
      format: z.enum(['pdf', 'csv']).default('pdf'),
    });
    const parsed = schema.parse(req.body);
    const analysis = await AnalysisModel.findOne({
      analysisId: parsed.analysisId,
      userId: req.user!.userId,
    }).lean();
    if (!analysis) {
      res.status(404).json({ error: 'Analysis record not found.' });
      return;
    }

    const reportId = `RPT-${crypto.randomBytes(4).toString('hex').toUpperCase()}`;
    const filename = `${reportId}_${analysis.analysisId}.${parsed.format}`;
    const filePath = path.join(env.reportsDir, filename);

    if (parsed.format === 'csv') {
      const header = 'analysis_id,model_key,status,detection_index,label,confidence,x1,y1,x2,y2\n';
      const rows =
        analysis.detections.length > 0
          ? analysis.detections
              .map(
                (d, idx) =>
                  `${analysis.analysisId},${analysis.modelKey},${analysis.status},${idx + 1},${d.label},${d.confidence},${d.bbox_xyxy.join(',')}`
              )
              .join('\n')
          : `${analysis.analysisId},${analysis.modelKey},${analysis.status},0,none,0,0,0,0,0`;
      fs.writeFileSync(filePath, header + rows + '\n', 'utf-8');
    } else {
      await new Promise<void>((resolve, reject) => {
        const pdf = new PDFDocument({ margin: 50 });
        const stream = fs.createWriteStream(filePath);
        pdf.pipe(stream);

        pdf.fontSize(20).fillColor('#0B192C').text('JANANETRA AI — Analysis Report');
        pdf.moveDown(0.5);
        pdf.fontSize(10).fillColor('#475569').text(`Report ID: ${reportId}`);
        pdf.text(`Analysis ID: ${analysis.analysisId}`);
        pdf.text(`Generated At: ${new Date().toISOString()}`);
        pdf.moveDown();

        pdf.fontSize(12).fillColor('#0F172A').text('Inference Summary', { underline: true });
        pdf.moveDown(0.4);
        pdf.fontSize(10).text(`Model: ${analysis.modelKey} (v${analysis.modelVersion})`);
        pdf.text(`Status: ${analysis.status}`);
        pdf.text(`Confidence Threshold: ${analysis.confThreshold}`);
        pdf.text(
          `Detected Shrimp Count: ${analysis.detectionCount !== null ? analysis.detectionCount : 'Not available (checkpoint not loaded)'}`
        );
        pdf.text(`Inference Time: ${analysis.inferenceTimeMs !== null ? `${analysis.inferenceTimeMs} ms` : 'N/A'}`);
        if (analysis.notes) {
          pdf.moveDown(0.4);
          pdf.fillColor('#92400E').text(`Note: ${analysis.notes}`);
        }
        pdf.moveDown();

        if (analysis.originalPath && fs.existsSync(analysis.originalPath)) {
          try {
            pdf.fillColor('#0F172A').fontSize(11).text('Original Uploaded Image:');
            pdf.image(analysis.originalPath, { fit: [240, 180] });
            pdf.moveDown(0.5);
          } catch {
            // Skip image embed if unsupported format
          }
        }
        if (analysis.annotatedPath && fs.existsSync(analysis.annotatedPath)) {
          try {
            pdf.fillColor('#0F172A').fontSize(11).text('Annotated Detection Output:');
            pdf.image(analysis.annotatedPath, { fit: [240, 180] });
            pdf.moveDown(0.5);
          } catch {
            // Skip image embed if unsupported format
          }
        }

        pdf.moveDown();
        pdf.fontSize(8).fillColor('#64748B').text(
          'Scientific Integrity Notice: Jananetra AI never fabricates shrimp counts, confidence scores, or evaluation metrics. ' +
            'All values in this report originate directly from actual model outputs or honest system states.'
        );
        pdf.end();
        stream.on('finish', resolve);
        stream.on('error', reject);
      });
    }

    const reportDoc = await ReportModel.create({
      reportId,
      userId: req.user!.userId,
      analysisId: analysis.analysisId,
      format: parsed.format,
      filename,
      filePath,
    });

    res.status(201).json({
      ...reportDoc.toObject(),
      downloadUrl: `/api/reports/${reportId}/download`,
    });
  } catch (err) {
    next(err);
  }
});

router.get('/:id/download', requireAuth, async (req: AuthenticatedRequest, res: Response, next) => {
  try {
    const report = await ReportModel.findOne({
      reportId: req.params.id,
      userId: req.user!.userId,
    }).lean();
    if (!report || !fs.existsSync(report.filePath)) {
      res.status(404).json({ error: 'Report file not found.' });
      return;
    }
    res.download(report.filePath, report.filename);
  } catch (err) {
    next(err);
  }
});

export default router;
