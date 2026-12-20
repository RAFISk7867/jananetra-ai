import { Router, Response } from 'express';
import bcrypt from 'bcryptjs';
import { z } from 'zod';
import { UserModel } from '../models/User';
import { AuthenticatedRequest, requireAuth, signToken } from '../middleware/auth';

const router = Router();

const registerSchema = z.object({
  name: z.string().min(2).max(120),
  email: z.string().email().max(180),
  password: z.string().min(6).max(128),
});

const loginSchema = z.object({
  email: z.string().email(),
  password: z.string().min(1),
});

const updateProfileSchema = z.object({
  name: z.string().min(2).max(120).optional(),
  defaultModelKey: z.enum(['yolov12_dualattn', 'rtdetr_swindconv', 'baseline_convfpn']).optional(),
  defaultConfThreshold: z.number().min(0.05).max(0.95).optional(),
});

const changePasswordSchema = z.object({
  currentPassword: z.string().min(1),
  newPassword: z.string().min(6).max(128),
});

router.post('/register', async (req, res, next) => {
  try {
    const parsed = registerSchema.parse(req.body);
    const existing = await UserModel.findOne({ email: parsed.email.toLowerCase() });
    if (existing) {
      res.status(409).json({ error: 'An account with this email already exists.' });
      return;
    }
    const passwordHash = await bcrypt.hash(parsed.password, 12);
    const user = await UserModel.create({
      name: parsed.name,
      email: parsed.email.toLowerCase(),
      passwordHash,
    });
    const token = signToken({ userId: String(user._id), email: user.email, role: user.role });
    res.status(201).json({
      token,
      user: {
        id: String(user._id),
        name: user.name,
        email: user.email,
        role: user.role,
        defaultModelKey: user.defaultModelKey,
        defaultConfThreshold: user.defaultConfThreshold,
      },
    });
  } catch (err) {
    next(err);
  }
});

router.post('/login', async (req, res, next) => {
  try {
    const parsed = loginSchema.parse(req.body);
    const user = await UserModel.findOne({ email: parsed.email.toLowerCase() });
    if (!user) {
      res.status(401).json({ error: 'Invalid email or password.' });
      return;
    }
    const ok = await bcrypt.compare(parsed.password, user.passwordHash);
    if (!ok) {
      res.status(401).json({ error: 'Invalid email or password.' });
      return;
    }
    const token = signToken({ userId: String(user._id), email: user.email, role: user.role });
    res.json({
      token,
      user: {
        id: String(user._id),
        name: user.name,
        email: user.email,
        role: user.role,
        defaultModelKey: user.defaultModelKey,
        defaultConfThreshold: user.defaultConfThreshold,
      },
    });
  } catch (err) {
    next(err);
  }
});

router.post('/logout', requireAuth, (_req, res) => {
  res.json({ status: 'logged_out' });
});

router.get('/me', requireAuth, async (req: AuthenticatedRequest, res: Response, next) => {
  try {
    const user = await UserModel.findById(req.user!.userId).select('-passwordHash');
    if (!user) {
      res.status(404).json({ error: 'User not found.' });
      return;
    }
    res.json({
      id: String(user._id),
      name: user.name,
      email: user.email,
      role: user.role,
      defaultModelKey: user.defaultModelKey,
      defaultConfThreshold: user.defaultConfThreshold,
      createdAt: user.createdAt,
    });
  } catch (err) {
    next(err);
  }
});

router.patch('/me', requireAuth, async (req: AuthenticatedRequest, res: Response, next) => {
  try {
    const parsed = updateProfileSchema.parse(req.body);
    const user = await UserModel.findByIdAndUpdate(req.user!.userId, parsed, { new: true }).select('-passwordHash');
    if (!user) {
      res.status(404).json({ error: 'User not found.' });
      return;
    }
    res.json({
      id: String(user._id),
      name: user.name,
      email: user.email,
      role: user.role,
      defaultModelKey: user.defaultModelKey,
      defaultConfThreshold: user.defaultConfThreshold,
    });
  } catch (err) {
    next(err);
  }
});

router.post('/change-password', requireAuth, async (req: AuthenticatedRequest, res: Response, next) => {
  try {
    const parsed = changePasswordSchema.parse(req.body);
    const user = await UserModel.findById(req.user!.userId);
    if (!user) {
      res.status(404).json({ error: 'User not found.' });
      return;
    }
    const ok = await bcrypt.compare(parsed.currentPassword, user.passwordHash);
    if (!ok) {
      res.status(401).json({ error: 'Current password is incorrect.' });
      return;
    }
    user.passwordHash = await bcrypt.hash(parsed.newPassword, 12);
    await user.save();
    res.json({ status: 'password_updated' });
  } catch (err) {
    next(err);
  }
});

export default router;
