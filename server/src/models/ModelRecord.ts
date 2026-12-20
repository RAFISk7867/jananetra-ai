import mongoose, { Schema, Document } from 'mongoose';

export interface IModelRecord extends Document {
  modelKey: string;
  displayName: string;
  architectureFamily: string;
  version: string;
  datasetVersion: string;
  checkpointPath: string;
  trainingStatus: 'awaiting_weights' | 'training' | 'ready';
  parameterCount: number;
  metrics: {
    precision: number | null;
    recall: number | null;
    f1: number | null;
    map50: number | null;
    map50_95: number | null;
    mae: number | null;
    rmse: number | null;
    fps: number | null;
  };
  limitations: string[];
  eigencamTargetLayer: string;
  createdAt: Date;
  updatedAt: Date;
}

const ModelRecordSchema = new Schema<IModelRecord>(
  {
    modelKey: { type: String, required: true, unique: true, index: true },
    displayName: { type: String, required: true },
    architectureFamily: { type: String, required: true },
    version: { type: String, default: '1.0.0' },
    datasetVersion: { type: String, default: 'PL-Detection v1 (pending download)' },
    checkpointPath: { type: String, required: true },
    trainingStatus: { type: String, enum: ['awaiting_weights', 'training', 'ready'], default: 'awaiting_weights' },
    parameterCount: { type: Number, default: 0 },
    metrics: {
      precision: { type: Number, default: null },
      recall: { type: Number, default: null },
      f1: { type: Number, default: null },
      map50: { type: Number, default: null },
      map50_95: { type: Number, default: null },
      mae: { type: Number, default: null },
      rmse: { type: Number, default: null },
      fps: { type: Number, default: null },
    },
    limitations: { type: [String], default: [] },
    eigencamTargetLayer: { type: String, default: '' },
  },
  { timestamps: true }
);

export const ModelRecordModel = mongoose.model<IModelRecord>('ModelRecord', ModelRecordSchema);
