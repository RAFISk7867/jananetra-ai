import mongoose, { Schema, Document, Types } from 'mongoose';

export interface IAnalysis extends Document {
  analysisId: string;
  userId: Types.ObjectId;
  mediaType: 'image' | 'video';
  originalFilename: string;
  originalPath: string;
  annotatedFilename: string | null;
  annotatedPath: string | null;
  modelKey: string;
  modelVersion: string;
  detectionCount: number | null;
  detections: Array<{ label: string; confidence: number; bbox_xyxy: number[] }>;
  confThreshold: number;
  inferenceTimeMs: number | null;
  status: 'completed' | 'checkpoint_unavailable' | 'failed';
  notes: string | null;
  createdAt: Date;
  updatedAt: Date;
}

const AnalysisSchema = new Schema<IAnalysis>(
  {
    analysisId: { type: String, required: true, unique: true, index: true },
    userId: { type: Schema.Types.ObjectId, ref: 'User', required: true, index: true },
    mediaType: { type: String, enum: ['image', 'video'], default: 'image' },
    originalFilename: { type: String, required: true },
    originalPath: { type: String, required: true },
    annotatedFilename: { type: String, default: null },
    annotatedPath: { type: String, default: null },
    modelKey: { type: String, required: true, index: true },
    modelVersion: { type: String, default: '1.0.0' },
    detectionCount: { type: Number, default: null },
    detections: {
      type: [
        new Schema(
          {
            label: { type: String, required: true },
            confidence: { type: Number, required: true },
            bbox_xyxy: { type: [Number], required: true },
          },
          { _id: false }
        ),
      ],
      default: [],
    },
    confThreshold: { type: Number, required: true, default: 0.35 },
    inferenceTimeMs: { type: Number, default: null },
    status: {
      type: String,
      enum: ['completed', 'checkpoint_unavailable', 'failed'],
      default: 'completed',
    },
    notes: { type: String, default: null },
  },
  { timestamps: true }
);

AnalysisSchema.index({ userId: 1, createdAt: -1 });

export const AnalysisModel = mongoose.model<IAnalysis>('Analysis', AnalysisSchema);
