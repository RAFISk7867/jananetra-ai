import dotenv from 'dotenv';
import path from 'path';

dotenv.config({ path: path.resolve(__dirname, '../../../.env') });

const PROJECT_ROOT = path.resolve(__dirname, '../../..');

export const env = {
  port: Number(process.env.NODE_PORT || process.env.PORT || 5000),
  nodeEnv: process.env.NODE_ENV || 'development',
  mongoUri: process.env.MONGODB_URI || 'mongodb://127.0.0.1:27017/jananetra_ai',
  jwtSecret: process.env.JWT_SECRET_KEY || 'jananetra-dev-secret-change-in-production',
  jwtExpiresIn: process.env.JWT_EXPIRES_IN || '24h',
  corsOrigin: process.env.CORS_ORIGINS || 'http://localhost:5173,http://127.0.0.1:5173',
  mlServiceUrl: (process.env.ML_SERVICE_URL || 'http://127.0.0.1:8001').replace(/\/$/, ''),
  mlInternalApiKey: process.env.ML_INTERNAL_API_KEY || '',
  projectRoot: PROJECT_ROOT,
  uploadsDir: path.resolve(PROJECT_ROOT, 'uploads'),
  resultsDir: path.resolve(PROJECT_ROOT, 'results'),
  reportsDir: path.resolve(PROJECT_ROOT, 'results/reports'),
  datasetsDir: path.resolve(PROJECT_ROOT, 'datasets'),
  maxUploadBytes: Number(process.env.MAX_UPLOAD_MB || 25) * 1024 * 1024,
};
