import axios from 'axios';
import { env } from '../config/env';

export const mlClient = axios.create({
  baseURL: env.mlServiceUrl,
  timeout: 120000,
  headers: env.mlInternalApiKey ? { 'X-Internal-API-Key': env.mlInternalApiKey } : {},
});
