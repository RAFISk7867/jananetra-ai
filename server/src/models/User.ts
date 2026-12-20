import mongoose, { Schema, Document } from 'mongoose';

export interface IUser extends Document {
  name: string;
  email: string;
  passwordHash: string;
  role: 'researcher' | 'operator' | 'admin';
  defaultModelKey: string;
  defaultConfThreshold: number;
  createdAt: Date;
  updatedAt: Date;
}

const UserSchema = new Schema<IUser>(
  {
    name: { type: String, required: true, trim: true, maxlength: 120 },
    email: { type: String, required: true, unique: true, lowercase: true, trim: true, index: true },
    passwordHash: { type: String, required: true },
    role: { type: String, enum: ['researcher', 'operator', 'admin'], default: 'researcher' },
    defaultModelKey: { type: String, default: 'yolov12_dualattn' },
    defaultConfThreshold: { type: Number, default: 0.35, min: 0.05, max: 0.95 },
  },
  { timestamps: true }
);

export const UserModel = mongoose.model<IUser>('User', UserSchema);
