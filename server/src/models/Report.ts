import mongoose, { Schema, Document, Types } from 'mongoose';

export interface IReport extends Document {
  reportId: string;
  userId: Types.ObjectId;
  analysisId: string;
  format: 'pdf' | 'csv';
  filename: string;
  filePath: string;
  createdAt: Date;
}

const ReportSchema = new Schema<IReport>(
  {
    reportId: { type: String, required: true, unique: true, index: true },
    userId: { type: Schema.Types.ObjectId, ref: 'User', required: true, index: true },
    analysisId: { type: String, required: true, index: true },
    format: { type: String, enum: ['pdf', 'csv'], required: true },
    filename: { type: String, required: true },
    filePath: { type: String, required: true },
  },
  { timestamps: true }
);

export const ReportModel = mongoose.model<IReport>('Report', ReportSchema);
