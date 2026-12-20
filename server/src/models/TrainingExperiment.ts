import mongoose, { Schema, Document, Types } from 'mongoose';

export interface ITrainingExperiment extends Document {
  experimentId: string;
  userId?: Types.ObjectId;
  modelKey: string;
  datasetPath: string;
  hyperparameters: Record<string, unknown>;
  status: 'pending' | 'running' | 'completed' | 'stopped' | 'failed';
  currentEpoch: number;
  totalEpochs: number;
  lossHistory: Array<{ epoch: number; train_loss: number; lr: number }>;
  bestLoss: number | null;
  bestCheckpoint: string | null;
  hardware: Record<string, unknown>;
  error: string | null;
  durationSeconds: number;
  createdAt: Date;
  updatedAt: Date;
}

const TrainingExperimentSchema = new Schema<ITrainingExperiment>(
  {
    experimentId: { type: String, required: true, unique: true, index: true },
    userId: { type: Schema.Types.ObjectId, ref: 'User', index: true },
    modelKey: { type: String, required: true, index: true },
    datasetPath: { type: String, required: true },
    hyperparameters: { type: Schema.Types.Mixed, default: {} },
    status: {
      type: String,
      enum: ['pending', 'running', 'completed', 'stopped', 'failed'],
      default: 'pending',
    },
    currentEpoch: { type: Number, default: 0 },
    totalEpochs: { type: Number, default: 10 },
    lossHistory: {
      type: [
        new Schema(
          {
            epoch: { type: Number, required: true },
            train_loss: { type: Number, required: true },
            lr: { type: Number, required: true },
          },
          { _id: false }
        ),
      ],
      default: [],
    },
    bestLoss: { type: Number, default: null },
    bestCheckpoint: { type: String, default: null },
    hardware: { type: Schema.Types.Mixed, default: {} },
    error: { type: String, default: null },
    durationSeconds: { type: Number, default: 0 },
  },
  { timestamps: true }
);

export const TrainingExperimentModel = mongoose.model<ITrainingExperiment>(
  'TrainingExperiment',
  TrainingExperimentSchema
);
