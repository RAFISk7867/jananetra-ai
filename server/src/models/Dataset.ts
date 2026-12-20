import mongoose, { Schema, Document } from 'mongoose';

export interface IDataset extends Document {
  name: string;
  sourceUrl: string;
  version: string;
  license: string;
  imageCount: number;
  labelCount: number;
  classNames: string[];
  splitCounts: Record<string, number>;
  annotationFormat: string;
  status: 'not_downloaded' | 'inspected' | 'validated' | 'empty_dataset' | 'dataset_missing';
  validationReport: Record<string, unknown>;
  createdAt: Date;
  updatedAt: Date;
}

const DatasetSchema = new Schema<IDataset>(
  {
    name: { type: String, required: true, unique: true, trim: true },
    sourceUrl: { type: String, required: true },
    version: { type: String, default: '1' },
    license: { type: String, default: 'Verify downloaded README.roboflow.txt' },
    imageCount: { type: Number, default: 0 },
    labelCount: { type: Number, default: 0 },
    classNames: { type: [String], default: ['shrimp'] },
    splitCounts: { type: Schema.Types.Mixed, default: {} },
    annotationFormat: { type: String, default: 'YOLO' },
    status: {
      type: String,
      enum: ['not_downloaded', 'inspected', 'validated', 'empty_dataset', 'dataset_missing'],
      default: 'not_downloaded',
    },
    validationReport: { type: Schema.Types.Mixed, default: {} },
  },
  { timestamps: true }
);

export const DatasetModel = mongoose.model<IDataset>('Dataset', DatasetSchema);
