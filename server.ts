import express from 'express';
import fs from 'fs';
import http from 'http';
import os from 'os';
import path from 'path';
import { fileURLToPath } from 'url';
import dotenv from 'dotenv';
import multer from 'multer';
import { verifyAdminRequest } from './server/auth';
import {
  ALLOWED_EXTENSIONS,
  MAX_UPLOAD_BYTES,
  ocrSpecificPdfPages,
  parseUploadedDocument,
  renderPdfPagePngCached,
  resolveSafeStoragePath,
} from './server/parsers';
import {
  AI_MODEL_CONFIG,
  classifyQueryComplexity,
  detectChatIntent,
  COMPACT_BASE_SYSTEM_INSTRUCTION,
  COMPACT_MODE_INSTRUCTIONS,
} from './server/aiConfig';
import { aiMetrics } from './server/metrics';
import {
  classifyGeminiError,
  embedTexts,
  ensureChunkEmbeddings,
  generateContentStreamWithFallback,
  generateContentWithFallback,
  getActiveAiProviderInfo,
  getRagCacheStats,
  isAnyAiConfigured,
  isGeminiConfigured,
  NO_SOURCE_FOUND_NOTICE,
  normalizeVietnamese,
  searchKnowledgeBase,
  toFriendlyAiErrorMessage,
} from './server/rag';
import {
  getKnowledgeStore,
  getKnowledgeStoreSnapshot,
  saveKnowledgeStore,
  warmEmbeddingsInBackground,
} from './server/store';
import type { GradeLevel, SourceDocumentRecord } from './server/types';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const APP_ROOT = __dirname;

const PORT = Number(process.env.PORT) || 3000;
const RATE_WINDOW_MS = Number(process.env.AI_RATE_LIMIT_WINDOW_MS) || 60_000;
const RATE_MAX_REQUESTS = Number(process.env.AI_RATE_LIMIT_MAX_REQUESTS) || 25;

let UPLOADS_DIR = path.resolve(APP_ROOT, 'server', 'uploads');
try {
  fs.mkdirSync(UPLOADS_DIR, { recursive: true });
} catch {
  UPLOADS_DIR = path.join(os.tmpdir(), 'toanhoc-vippro', 'uploads');
  fs.mkdirSync(UPLOADS_DIR, { recursive: true });
}

// Bounded in-memory sliding window rate limiter per bucket & client IP
const rateBuckets = new Map<string, Map<string, number[]>>();
const MAX_RATE_IPS_PER_BUCKET = 5000;

function checkRateLimit(
  bucketName: string,
  ip: string,
  windowMs = RATE_WINDOW_MS,
  maxRequests = RATE_MAX_REQUESTS
): { allowed: boolean; retryAfterSec: number } {
  const now = Date.now();
  let bucket = rateBuckets.get(bucketName);
  if (!bucket) {
    bucket = new Map();
    rateBuckets.set(bucketName, bucket);
  }
  if (bucket.size > MAX_RATE_IPS_PER_BUCKET) {
    for (const [k, list] of bucket.entries()) {
      const fresh = list.filter((ts) => now - ts < windowMs);
      if (fresh.length === 0) bucket.delete(k);
      else bucket.set(k, fresh);
    }
    while (bucket.size > MAX_RATE_IPS_PER_BUCKET) {
      const oldestKey = bucket.keys().next().value;
      if (oldestKey === undefined) break;
      bucket.delete(oldestKey);
    }
  }
  const timestamps = (bucket.get(ip) || []).filter((ts) => now - ts < windowMs);
  if (timestamps.length >= maxRequests) {
    const oldest = timestamps[0];
    const retryAfterSec = Math.max(1, Math.ceil((windowMs - (now - oldest)) / 1000));
    bucket.set(ip, timestamps);
    return { allowed: false, retryAfterSec };
  }
  timestamps.push(now);
  bucket.set(ip, timestamps);
  return { allowed: true, retryAfterSec: 0 };
}

interface CachedQaReply {
  reply: string;
  model: string;
  citations: Awaited<ReturnType<typeof searchKnowledgeBase>>['citations'];
  sourceUsed: 'sgk' | 'supplement' | 'general_fallback';
  embeddingUsed: boolean;
  expiresAt: number;
}

const qaResponseCache = new Map<string, CachedQaReply>();

function getCachedQaReply(key: string): CachedQaReply | null {
  const entry = qaResponseCache.get(key);
  if (!entry) return null;
  if (Date.now() > entry.expiresAt) {
    qaResponseCache.delete(key);
    return null;
  }
  qaResponseCache.delete(key);
  qaResponseCache.set(key, entry);
  return entry;
}

function setCachedQaReply(key: string, value: Omit<CachedQaReply, 'expiresAt'>): void {
  if (qaResponseCache.has(key)) {
    qaResponseCache.delete(key);
  } else if (qaResponseCache.size >= AI_MODEL_CONFIG.qaCacheMaxEntries) {
    const oldest = qaResponseCache.keys().next().value;
    if (oldest !== undefined) qaResponseCache.delete(oldest);
  }
  qaResponseCache.set(key, {
    ...value,
    expiresAt: Date.now() + AI_MODEL_CONFIG.qaCacheTtlMs,
  });
}

function sanitizeDocumentPublic(doc: SourceDocumentRecord) {
  const { diskPath: _hidden, ...rest } = doc;
  return rest;
}

const upload = multer({
  storage: multer.diskStorage({
    destination: (_req, _file, cb) => cb(null, UPLOADS_DIR),
    filename: (_req, file, cb) => {
      const ext = path.extname(file.originalname).toLowerCase();
      const base = path
        .basename(file.originalname, ext)
        .replace(/[^a-zA-Z0-9_-]/g, '_')
        .slice(0, 60);
      cb(null, `doc_${Date.now()}_${base}${ext}`);
    },
  }),
  limits: { fileSize: MAX_UPLOAD_BYTES },
  fileFilter: (_req, file, cb) => {
    const ext = path.extname(file.originalname).toLowerCase();
    if (!ALLOWED_EXTENSIONS.has(ext)) {
      cb(new Error(`Định dạng tệp "${ext}" chưa được hỗ trợ. Hỗ trợ: PDF, DOCX, DOC, PPTX, PPT, TXT, MD, PNG, JPG, JPEG, WEBP.`));
      return;
    }
    cb(null, true);
  },
});

function asyncHandler(
  fn: (req: express.Request, res: express.Response, next: express.NextFunction) => Promise<void>
): express.RequestHandler {
  return (req, res, next) => {
    Promise.resolve(fn(req, res, next)).catch(next);
  };
}

async function startServer() {
  const app = express();
  const httpServer = http.createServer(app);
  app.set('trust proxy', 1);
  const allowedOrigins = (process.env.CORS_ALLOWED_ORIGIN || '')
    .split(',')
    .map((o) => o.trim())
    .filter(Boolean);

  app.use((req, res, next) => {
    // Allow Firebase Google Sign-In popup communication on shared Cloud Run origins
    res.setHeader('Cross-Origin-Opener-Policy', 'same-origin-allow-popups');
    const origin = req.headers.origin;
    if (origin && allowedOrigins.length > 0 && allowedOrigins.includes(origin)) {
      res.setHeader('Access-Control-Allow-Origin', origin);
      res.setHeader('Vary', 'Origin');
      res.setHeader('Access-Control-Allow-Headers', 'Content-Type, Authorization');
      res.setHeader('Access-Control-Allow-Methods', 'GET, POST, PATCH, DELETE, OPTIONS');
      if (req.method === 'OPTIONS') {
        res.status(204).end();
        return;
      }
    }
    next();
  });
  app.use(express.json({ limit: '18mb' }));

  // Ensure SGK assets are always reachable cleanly at /assets/aistudio
  app.use('/assets/aistudio', express.static(path.resolve(APP_ROOT, 'public', 'assets', 'aistudio')));

  app.get('/healthz', (_req, res) => {
    res.status(200).json({ ok: true });
  });

  app.get('/api/health', (_req, res) => {
    try {
      const store = getKnowledgeStoreSnapshot();
      const providerInfo = getActiveAiProviderInfo();
      res.status(200).json({
        ok: true,
        ready: Boolean(store),
        aiConfigured: isAnyAiConfigured(),
        aiProvider: providerInfo.activeProvider,
        geminiConfigured: isGeminiConfigured(),
        model: providerInfo.activeModel,
        fastModel: AI_MODEL_CONFIG.fastModel,
        fallbackModel: AI_MODEL_CONFIG.fallbackModel,
        embeddingModel: AI_MODEL_CONFIG.embeddingModel,
        documentsCount: store ? store.documents.filter((d) => d.confirmed).length : 0,
        chunksCount: store ? store.chunks.filter((c) => c.confirmed).length : 0,
        formulasCount: store ? store.formulas.length : 0,
      });
    } catch (err) {
      res.status(200).json({
        ok: true,
        ready: false,
        aiConfigured: false,
        geminiConfigured: false,
        error: err instanceof Error ? err.message : 'Health check partial',
      });
    }
  });

  app.get('/api/ai/metrics', (_req, res) => {
    res.json({
      ...aiMetrics.getSnapshot(),
      models: {
        primary: AI_MODEL_CONFIG.primaryModel,
        fast: AI_MODEL_CONFIG.fastModel,
        fallback: AI_MODEL_CONFIG.fallbackModel,
        embedding: AI_MODEL_CONFIG.embeddingModel,
      },
      caches: {
        ...getRagCacheStats(),
        qaResponseCacheSize: qaResponseCache.size,
      },
    });
  });

  // --- Public Knowledge & Source Endpoints ---
  app.get('/api/knowledge/documents', asyncHandler(async (req, res) => {
    const store = await getKnowledgeStore();
    const includeAll = req.query.includeUnconfirmed === '1';
    if (includeAll) {
      const auth = await verifyAdminRequest(req);
      if (!auth.ok) {
        res.status(auth.status).json({ error: auth.error });
        return;
      }
      res.json({
        documents: store.documents.map(sanitizeDocumentPublic),
        lastIndexedIso: store.lastIndexedIso,
        totalChunks: store.chunks.length,
        embeddedChunks: store.chunks.filter((c) => c.embedding && c.embedding.length > 0).length,
      });
      return;
    }

    res.json({
      documents: store.documents.filter((d) => d.confirmed).map(sanitizeDocumentPublic),
      lastIndexedIso: store.lastIndexedIso,
    });
  }));

  app.get('/api/knowledge/lessons', asyncHandler(async (_req, res) => {
    const store = await getKnowledgeStore();
    res.json({ lessons: store.lessons });
  }));

  app.get('/api/knowledge/formulas', asyncHandler(async (req, res) => {
    const store = await getKnowledgeStore();
    const category = typeof req.query.category === 'string' ? req.query.category.trim() : '';
    const gradeNum = req.query.grade ? Number(req.query.grade) : null;
    let list = store.formulas;
    if (category && category !== 'all') {
      list = list.filter((f) => f.category === category);
    }
    if (gradeNum === 10 || gradeNum === 11 || gradeNum === 12) {
      list = list.filter((f) => f.grade === gradeNum);
    }
    res.json({ formulas: list });
  }));

  app.get('/api/knowledge/chunks', asyncHandler(async (req, res) => {
    const store = await getKnowledgeStore();
    const docId = typeof req.query.docId === 'string' ? req.query.docId.trim() : '';
    const includeUnconfirmed = req.query.includeUnconfirmed === '1';
    if (includeUnconfirmed) {
      const auth = await verifyAdminRequest(req);
      if (!auth.ok) {
        res.status(auth.status).json({ error: auth.error });
        return;
      }
    }

    let list = store.chunks.filter((c) => includeUnconfirmed || c.confirmed);
    if (docId) list = list.filter((c) => c.documentId === docId);

    const limit = Math.min(120, Math.max(1, Number(req.query.limit) || 60));
    res.json({
      chunks: list.slice(0, limit).map(({ embedding, ...rest }) => ({
        ...rest,
        hasEmbedding: Boolean(embedding && embedding.length > 0),
      })),
      total: list.length,
    });
  }));

  app.post('/api/knowledge/search', asyncHandler(async (req, res) => {
    const clientIp = req.ip || req.socket.remoteAddress || 'unknown';
    const rate = checkRateLimit('knowledge_search', clientIp, 60_000, 60);
    if (!rate.allowed) {
      res.setHeader('Retry-After', String(rate.retryAfterSec));
      res.status(429).json({ error: `Bạn đang tìm kiếm quá nhanh. Vui lòng thử lại sau ${rate.retryAfterSec} giây.` });
      return;
    }
    const { query, gradeHint, topK } = req.body ?? {};
    if (typeof query !== 'string' || !query.trim()) {
      res.status(400).json({ error: 'Từ khóa tìm kiếm không được để trống.' });
      return;
    }
    const store = await getKnowledgeStore();
    const grade = gradeHint === 10 || gradeHint === 11 || gradeHint === 12 ? gradeHint : null;
    const result = await searchKnowledgeBase(store, query.trim().slice(0, 1000), {
      topK: Math.min(12, Math.max(1, Number(topK) || 6)),
      gradeHint: grade,
      includeUnconfirmed: false,
    });

    res.json({
      sourceUsed: result.sourceUsed,
      embeddingUsed: result.embeddingUsed,
      citations: result.citations,
      results: result.chunks.map(({ chunk: { embedding: _e, ...rest }, score, matchedKeywords }) => ({
        ...rest,
        score,
        matchedKeywords,
      })),
    });
  }));

  // Safe file download/view for uploaded documents
  app.get('/api/sources/file/:docId', asyncHandler(async (req, res) => {
    const store = await getKnowledgeStore();
    const doc = store.documents.find((d) => d.id === req.params.docId);
    if (!doc) {
      res.status(404).json({ error: 'Không tìm thấy tài liệu.' });
      return;
    }
    if (!doc.confirmed) {
      const auth = await verifyAdminRequest(req);
      if (!auth.ok) {
        res.status(403).json({ error: 'Tài liệu chưa được quản trị viên xác nhận công khai.' });
        return;
      }
    }
    const safeUpload = resolveSafeStoragePath(UPLOADS_DIR, doc.diskPath);
    const safePublic = resolveSafeStoragePath(
      path.resolve(APP_ROOT, 'public', 'assets', 'aistudio'),
      doc.diskPath
    );
    const target = safeUpload || safePublic;
    if (!target || !fs.existsSync(target)) {
      res.status(404).json({ error: 'Tệp nguồn không tồn tại trên đĩa.' });
      return;
    }
    res.sendFile(target);
  }));

  // Cached PNG page renderer for any PDF document (especially scanned SGK pages!)
  app.get('/api/sources/page-image/:docId/:pageNumber', asyncHandler(async (req, res) => {
    const clientIp = req.ip || req.socket.remoteAddress || 'unknown';
    const rate = checkRateLimit('page_render', clientIp, 60_000, 90);
    if (!rate.allowed) {
      res.setHeader('Retry-After', String(rate.retryAfterSec));
      res.status(429).json({ error: `Quá nhiều yêu cầu kết xuất trang. Vui lòng thử lại sau ${rate.retryAfterSec} giây.` });
      return;
    }
    const store = await getKnowledgeStore();
    const doc = store.documents.find((d) => d.id === req.params.docId);
    const pageNumber = Number(req.params.pageNumber);
    if (!doc || !Number.isInteger(pageNumber) || pageNumber < 1 || pageNumber > Math.max(1, doc.totalPages)) {
      res.status(404).json({ error: 'Trang tài liệu không hợp lệ.' });
      return;
    }
    if (!doc.confirmed) {
      const auth = await verifyAdminRequest(req);
      if (!auth.ok) {
        res.status(403).json({ error: 'Tài liệu chưa được xác nhận công khai.' });
        return;
      }
    }
    try {
      const pngBuffer = await renderPdfPagePngCached(doc.diskPath, doc.id, pageNumber);
      if (!pngBuffer) {
        res.status(404).json({ error: 'Không thể kết xuất hình ảnh trang PDF.' });
        return;
      }
      res.setHeader('Content-Type', 'image/png');
      res.setHeader('Cache-Control', 'public, max-age=86400');
      res.send(pngBuffer);
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Lỗi kết xuất trang PDF.' });
    }
  }));

  // --- Admin Protected Document & Knowledge Management Routes ---
  app.post('/api/admin/documents/upload', (req, res) => {
    upload.single('file')(req, res, async (uploadErr) => {
      if (uploadErr) {
        res.status(400).json({ error: uploadErr instanceof Error ? uploadErr.message : 'Lỗi tải tệp lên.' });
        return;
      }

      const auth = await verifyAdminRequest(req);
      if (!auth.ok || !auth.user) {
        if (req.file?.path && fs.existsSync(req.file.path)) {
          fs.unlinkSync(req.file.path);
        }
        res.status(auth.status).json({ error: auth.error });
        return;
      }

      if (!req.file) {
        res.status(400).json({ error: 'Vui lòng chọn tệp tài liệu cần tải lên.' });
        return;
      }

      const safeFilePath = resolveSafeStoragePath(UPLOADS_DIR, req.file.path);
      if (!safeFilePath) {
        res.status(400).json({ error: 'Đường dẫn tệp không hợp lệ.' });
        return;
      }

      try {
        const body = req.body ?? {};
        const docId = `doc_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
        const title =
          typeof body.title === 'string' && body.title.trim()
            ? body.title.trim().slice(0, 220)
            : req.file.originalname;
        const parsedGrade = Number(body.grade);
        const gradeHint: GradeLevel | null =
          parsedGrade === 10 || parsedGrade === 11 || parsedGrade === 12 ? parsedGrade : null;
        const book = typeof body.book === 'string' ? body.book.trim().slice(0, 120) : 'Tài liệu bổ sung';
        const volume = typeof body.volume === 'string' ? body.volume.trim().slice(0, 80) : '';
        const chapterHint = typeof body.chapterHint === 'string' ? body.chapterHint.trim().slice(0, 160) : '';
        const lessonHint = typeof body.lessonHint === 'string' ? body.lessonHint.trim().slice(0, 160) : '';
        const autoConfirm = body.confirmed === 'true' || body.confirmed === true;
        const fileUrl = `/api/sources/file/${docId}`;

        const parsed = await parseUploadedDocument({
          documentId: docId,
          filePath: safeFilePath,
          fileName: req.file.originalname,
          mimeType: req.file.mimetype,
          fileUrl,
          gradeHint,
          book,
          volume,
          chapterHint,
          lessonHint,
          confirmed: autoConfirm,
          isCoreSgk: false,
          maxAutoOcrPages: 8,
        });

        // Generate embeddings for extracted chunks
        if (parsed.chunks.length > 0 && isGeminiConfigured()) {
          const texts = parsed.chunks.map(
            (c) =>
              `Môn: Toán học | Lớp: ${c.grade ?? 'Chung'} | Sách: ${c.book} | Chương: ${c.chapter} | Bài: ${c.lesson}\n${c.content}`
          );
          const vectors = await embedTexts(texts);
          parsed.chunks.forEach((c, idx) => {
            if (vectors[idx]) c.embedding = vectors[idx]!;
          });
        }

        const now = new Date().toISOString();
        const newDoc: SourceDocumentRecord = {
          id: docId,
          title,
          fileName: req.file.originalname,
          mimeType: req.file.mimetype,
          fileSize: req.file.size,
          fileUrl,
          diskPath: safeFilePath,
          isCoreSgk: false,
          confirmed: autoConfirm,
          status: parsed.status,
          grade: parsed.detectedGrade ?? gradeHint,
          book,
          volume,
          chapterHint,
          lessonHint,
          totalPages: parsed.totalPages,
          processedPages: parsed.processedPages,
          chunkCount: parsed.chunks.length,
          ocrErrorPages: parsed.ocrErrorPages,
          needsReview: parsed.needsReview,
          uploadedBy: auth.user.uid,
          uploadedByEmail: auth.user.email,
          createdAtIso: now,
          updatedAtIso: now,
        };

        const store = await getKnowledgeStore();
        store.documents.unshift(newDoc);
        store.chunks.push(...parsed.chunks);
        saveKnowledgeStore(store);

        res.json({
          document: sanitizeDocumentPublic(newDoc),
          chunksCreated: parsed.chunks.length,
          ocrErrorPages: parsed.ocrErrorPages,
        });
      } catch (err) {
        console.error('Upload parse error:', err);
        res.status(500).json({
          error: err instanceof Error ? err.message : 'Lỗi xử lý tệp tài liệu.',
        });
      }
    });
  });

  app.patch('/api/admin/documents/:id', asyncHandler(async (req, res) => {
    const auth = await verifyAdminRequest(req);
    if (!auth.ok) {
      res.status(auth.status).json({ error: auth.error });
      return;
    }

    const store = await getKnowledgeStore();
    const doc = store.documents.find((d) => d.id === req.params.id);
    if (!doc) {
      res.status(404).json({ error: 'Không tìm thấy tài liệu.' });
      return;
    }

    const { title, grade, book, volume, chapterHint, lessonHint, confirmed } = req.body ?? {};
    if (typeof title === 'string' && title.trim()) doc.title = title.trim().slice(0, 220);
    if (grade === null || grade === 10 || grade === 11 || grade === 12) doc.grade = grade;
    if (typeof book === 'string') doc.book = book.trim().slice(0, 120);
    if (typeof volume === 'string') doc.volume = volume.trim().slice(0, 80);
    if (typeof chapterHint === 'string') doc.chapterHint = chapterHint.trim().slice(0, 160);
    if (typeof lessonHint === 'string') doc.lessonHint = lessonHint.trim().slice(0, 160);
    if (typeof confirmed === 'boolean') doc.confirmed = confirmed;

    doc.needsReview = doc.grade === null || doc.ocrErrorPages.length > 0;
    doc.updatedAtIso = new Date().toISOString();

    for (const chunk of store.chunks) {
      if (chunk.documentId === doc.id) {
        chunk.confirmed = doc.confirmed;
        if (doc.grade !== null) chunk.grade = doc.grade;
        chunk.book = doc.book;
        chunk.volume = doc.volume;
        if (doc.chapterHint && !chunk.chapter) chunk.chapter = doc.chapterHint;
        if (doc.lessonHint && !chunk.lesson) chunk.lesson = doc.lessonHint;
      }
    }

    saveKnowledgeStore(store);
    res.json({ document: sanitizeDocumentPublic(doc) });
  }));

  app.post('/api/admin/documents/:id/ocr-pages', asyncHandler(async (req, res) => {
    const auth = await verifyAdminRequest(req);
    if (!auth.ok) {
      res.status(auth.status).json({ error: auth.error });
      return;
    }

    if (!isGeminiConfigured()) {
      res.status(503).json({ error: 'Cần cấu hình GEMINI_API_KEY để chạy OCR đa phương thức cho các trang PDF.' });
      return;
    }

    const store = await getKnowledgeStore();
    const doc = store.documents.find((d) => d.id === req.params.id);
    if (!doc) {
      res.status(404).json({ error: 'Không tìm thấy tài liệu.' });
      return;
    }
    if (!doc.fileName.toLowerCase().endsWith('.pdf')) {
      res.status(400).json({ error: 'Chức năng OCR theo trang áp dụng cho tài liệu PDF.' });
      return;
    }

    const { startPage, endPage, pages } = req.body ?? {};
    let pageList: number[] = [];
    if (Array.isArray(pages)) {
      pageList = pages
        .map((n) => Number(n))
        .filter((n) => Number.isInteger(n) && n >= 1 && n <= doc.totalPages)
        .slice(0, 10);
    } else {
      const s = Math.max(1, Number(startPage) || 1);
      const e = Math.min(doc.totalPages, Math.max(s, Number(endPage) || s));
      for (let p = s; p <= e && pageList.length < 10; p++) {
        pageList.push(p);
      }
    }

    if (pageList.length === 0) {
      res.status(400).json({ error: 'Khoảng trang OCR không hợp lệ (tối đa 10 trang mỗi lượt).' });
      return;
    }

    const ocrOut = await ocrSpecificPdfPages({
      documentId: doc.id,
      filePath: doc.diskPath,
      fileName: doc.fileName,
      fileUrl: doc.fileUrl,
      pageNumbers: pageList,
      grade: doc.grade,
      book: doc.book,
      volume: doc.volume,
      chapterHint: doc.chapterHint,
      lessonHint: doc.lessonHint,
      confirmed: doc.confirmed,
      isCoreSgk: doc.isCoreSgk,
    });

    if (ocrOut.newChunks.length > 0) {
      const vectors = await embedTexts(
        ocrOut.newChunks.map((c) => `Môn: Toán học | ${c.title}\n${c.content}`)
      );
      ocrOut.newChunks.forEach((c, idx) => {
        if (vectors[idx]) c.embedding = vectors[idx]!;
      });

      // Replace existing OCR chunks for the exact re-OCRed pages (keeping core SGK structured chunks intact)
      const okPageSet = new Set(ocrOut.pageResults.filter((r) => r.status === 'ok').map((r) => r.pageNumber));
      store.chunks = store.chunks.filter(
        (c) => !(c.documentId === doc.id && c.id.includes('_ocr_') && c.pageNumber && okPageSet.has(c.pageNumber))
      );
      store.chunks.push(...ocrOut.newChunks);

      // Update error list
      const errMap = new Map(doc.ocrErrorPages.map((e) => [e.pageNumber, e]));
      for (const r of ocrOut.pageResults) {
        if (r.status === 'ok') {
          errMap.delete(r.pageNumber);
        } else {
          errMap.set(r.pageNumber, r);
        }
      }
      doc.ocrErrorPages = Array.from(errMap.values()).sort((a, b) => a.pageNumber - b.pageNumber);
      doc.chunkCount = store.chunks.filter((c) => c.documentId === doc.id).length;
      doc.processedPages = Math.max(doc.processedPages, doc.totalPages - doc.ocrErrorPages.length);
      doc.status = doc.ocrErrorPages.length === 0 ? 'processed' : 'partial';
      doc.updatedAtIso = new Date().toISOString();
      saveKnowledgeStore(store);
    }

    res.json({
      document: sanitizeDocumentPublic(doc),
      pageResults: ocrOut.pageResults,
      chunksCreated: ocrOut.newChunks.length,
    });
  }));

  app.post('/api/admin/documents/:id/reprocess', asyncHandler(async (req, res) => {
    const auth = await verifyAdminRequest(req);
    if (!auth.ok) {
      res.status(auth.status).json({ error: auth.error });
      return;
    }

    const store = await getKnowledgeStore();
    const doc = store.documents.find((d) => d.id === req.params.id);
    if (!doc) {
      res.status(404).json({ error: 'Không tìm thấy tài liệu.' });
      return;
    }

    if (doc.isCoreSgk) {
      // For core SGK, re-embed chunks cleanly
      await ensureChunkEmbeddings(store, 120);
      doc.updatedAtIso = new Date().toISOString();
      saveKnowledgeStore(store);
      res.json({ document: sanitizeDocumentPublic(doc), message: 'Đã lập lại chỉ mục vector cho SGK chuẩn.' });
      return;
    }

    const parsed = await parseUploadedDocument({
      documentId: doc.id,
      filePath: doc.diskPath,
      fileName: doc.fileName,
      mimeType: doc.mimeType,
      fileUrl: doc.fileUrl,
      gradeHint: doc.grade,
      book: doc.book,
      volume: doc.volume,
      chapterHint: doc.chapterHint,
      lessonHint: doc.lessonHint,
      confirmed: doc.confirmed,
      isCoreSgk: false,
      maxAutoOcrPages: 8,
    });

    if (parsed.chunks.length > 0 && isGeminiConfigured()) {
      const vectors = await embedTexts(parsed.chunks.map((c) => `${c.title}\n${c.content}`));
      parsed.chunks.forEach((c, idx) => {
        if (vectors[idx]) c.embedding = vectors[idx]!;
      });
    }

    store.chunks = store.chunks.filter((c) => c.documentId !== doc.id);
    store.chunks.push(...parsed.chunks);

    doc.status = parsed.status;
    doc.totalPages = parsed.totalPages;
    doc.processedPages = parsed.processedPages;
    doc.chunkCount = parsed.chunks.length;
    doc.ocrErrorPages = parsed.ocrErrorPages;
    doc.needsReview = parsed.needsReview;
    doc.updatedAtIso = new Date().toISOString();

    saveKnowledgeStore(store);
    res.json({ document: sanitizeDocumentPublic(doc) });
  }));

  app.post('/api/admin/documents/reindex', asyncHandler(async (req, res) => {
    const auth = await verifyAdminRequest(req);
    if (!auth.ok) {
      res.status(auth.status).json({ error: auth.error });
      return;
    }

    const store = await getKnowledgeStore();
    const newlyEmbedded = await ensureChunkEmbeddings(store, 200);
    saveKnowledgeStore(store);
    res.json({
      ok: true,
      newlyEmbedded,
      totalChunks: store.chunks.length,
      embeddedChunks: store.chunks.filter((c) => c.embedding && c.embedding.length > 0).length,
      lastIndexedIso: store.lastIndexedIso,
    });
  }));

  app.delete('/api/admin/documents/:id', asyncHandler(async (req, res) => {
    const auth = await verifyAdminRequest(req);
    if (!auth.ok) {
      res.status(auth.status).json({ error: auth.error });
      return;
    }

    const store = await getKnowledgeStore();
    const doc = store.documents.find((d) => d.id === req.params.id);
    if (!doc) {
      res.status(404).json({ error: 'Không tìm thấy tài liệu.' });
      return;
    }
    if (doc.isCoreSgk) {
      res.status(400).json({ error: 'Không thể xóa bộ SGK cốt lõi (có thể ẩn khỏi tra cứu bằng cách bỏ xác nhận).' });
      return;
    }

    const safePath = resolveSafeStoragePath(UPLOADS_DIR, doc.diskPath);
    if (safePath && fs.existsSync(safePath)) {
      fs.unlinkSync(safePath);
    }

    store.documents = store.documents.filter((d) => d.id !== doc.id);
    store.chunks = store.chunks.filter((c) => c.documentId !== doc.id);
    saveKnowledgeStore(store);

    res.json({ ok: true, deletedId: doc.id });
  }));

  app.post('/api/admin/rag-inspect', asyncHandler(async (req, res) => {
    const auth = await verifyAdminRequest(req);
    if (!auth.ok) {
      res.status(auth.status).json({ error: auth.error });
      return;
    }

    const { query, includeUnconfirmed = true, gradeHint = null, topK = 8 } = req.body ?? {};
    if (typeof query !== 'string' || !query.trim()) {
      res.status(400).json({ error: 'Vui lòng nhập câu hỏi kiểm tra truy xuất.' });
      return;
    }

    const store = await getKnowledgeStore();
    const result = await searchKnowledgeBase(store, query.trim().slice(0, 1000), {
      topK: Math.min(15, Math.max(1, Number(topK) || 8)),
      gradeHint: gradeHint === 10 || gradeHint === 11 || gradeHint === 12 ? gradeHint : null,
      includeUnconfirmed: Boolean(includeUnconfirmed),
    });

    res.json({
      sourceUsed: result.sourceUsed,
      embeddingUsed: result.embeddingUsed,
      detectedGrade: result.detectedGrade,
      citations: result.citations,
      retrievedChunks: result.chunks.map(({ chunk: { embedding: _e, ...rest }, score, matchedKeywords }) => ({
        ...rest,
        score,
        matchedKeywords,
      })),
    });
  }));

  // --- Upgraded Vippro AI Chatbot + Streaming + Complexity Routing + RAG + Cache ---
  async function prepareChatPayload(req: express.Request) {
    const clientIp = req.ip || req.socket.remoteAddress || 'unknown';
    const rate = checkRateLimit('ai_chat', clientIp, RATE_WINDOW_MS, RATE_MAX_REQUESTS);
    if (!rate.allowed) {
      return {
        ok: false as const,
        status: 429,
        retryAfterSec: rate.retryAfterSec,
        error: `Bạn đang gửi yêu cầu quá nhanh. Vui lòng thử lại sau ${rate.retryAfterSec} giây.`,
      };
    }

    if (!isAnyAiConfigured()) {
      return {
        ok: false as const,
        status: 503,
        error:
          'Chưa cấu hình khóa API AI trên máy chủ (GEMINI_API_KEY hoặc nhà cung cấp dự phòng). Vui lòng thêm khóa trong Settings > Secrets.',
        code: 'AI_KEY_MISSING',
      };
    }

    const {
      messages,
      mode = 'giai_tung_buoc',
      imageBase64,
      imageMimeType,
      fileBase64,
      fileMimeType,
      customAddon,
      activeLessonContext,
    } = req.body ?? {};

    if (!Array.isArray(messages) || messages.length === 0) {
      return { ok: false as const, status: 400, error: 'Danh sách tin nhắn không hợp lệ.' };
    }

    const sanitizedMessages: Array<{ role: 'user' | 'model'; text: string }> = [];
    for (const msg of messages.slice(-14)) {
      if (!msg || typeof msg.content !== 'string' || !msg.content.trim()) continue;
      const role = msg.role === 'assistant' || msg.role === 'model' ? 'model' : 'user';
      sanitizedMessages.push({
        role,
        text: msg.content.trim().slice(0, 8000),
      });
    }

    if (sanitizedMessages.length === 0) {
      return { ok: false as const, status: 400, error: 'Nội dung tin nhắn không được để trống.' };
    }

    const allowedImageTypes = new Set(['image/png', 'image/jpeg', 'image/webp']);
    const allowedDocTypes = new Set(['application/pdf']);

    const attachData = fileBase64 ?? imageBase64;
    const attachMime = fileMimeType ?? imageMimeType;
    const hasAttachment = Boolean(attachData && attachMime);

    if (attachData !== undefined && attachData !== null) {
      if (typeof attachData !== 'string' || attachData.length > 14_000_000) {
        return {
          ok: false as const,
          status: 400,
          error: 'Tệp/ảnh tải lên vượt quá dung lượng cho phép.',
        };
      }
      if (
        typeof attachMime !== 'string' ||
        (!allowedImageTypes.has(attachMime) && !allowedDocTypes.has(attachMime))
      ) {
        return {
          ok: false as const,
          status: 400,
          error: 'Chatbot hỗ trợ ảnh (PNG, JPEG, WebP) hoặc tệp PDF.',
        };
      }
    }

    const lastUserMessage = [...sanitizedMessages].reverse().find((m) => m.role === 'user')?.text || '';
    const trimmedAddon = typeof customAddon === 'string' ? customAddon.trim().slice(0, 1200) : '';
    const modeStr = String(mode);

    const intentResult = detectChatIntent({
      text: lastUserMessage,
      recentMessages: sanitizedMessages,
      selectedMode: modeStr,
      hasAttachment,
      hasActiveLessonContext: Boolean(activeLessonContext),
    });

    const routing = classifyQueryComplexity({
      text: lastUserMessage,
      mode: modeStr,
      intentResult,
      hasAttachment,
      messageCount: sanitizedMessages.length,
      hasCustomAddon: Boolean(trimmedAddon),
    });

    const lessonGrade =
      activeLessonContext?.grade === 10 ||
      activeLessonContext?.grade === 11 ||
      activeLessonContext?.grade === 12
        ? (activeLessonContext.grade as GradeLevel)
        : null;
    const activeLessonTitle =
      typeof activeLessonContext?.title === 'string' ? activeLessonContext.title : undefined;
    const activeChapter =
      typeof activeLessonContext?.chapter === 'string' ? activeLessonContext.chapter : undefined;

    const qaCacheKey = routing.allowQaCache
      ? `${modeStr}|${lessonGrade ?? 'x'}|${activeLessonTitle ?? ''}|${normalizeVietnamese(lastUserMessage)}`
      : null;

    if (qaCacheKey) {
      const hit = getCachedQaReply(qaCacheKey);
      if (hit) {
        return {
          ok: true as const,
          cachedHit: hit,
          routing,
          ragMs: 0,
          qaCacheKey,
          contents: [] as Array<{
            role: string;
            parts: Array<{ text: string } | { inlineData: { mimeType: string; data: string } }>;
          }>,
          systemInstruction: '',
          ragResult: {
            chunks: [],
            citations: hit.citations,
            sourceUsed: hit.sourceUsed,
            embeddingUsed: hit.embeddingUsed,
            detectedGrade: lessonGrade,
            ragMs: 0,
            cacheHit: true,
          },
        };
      }
    }

    const store = await getKnowledgeStore();
    const ragResult = await searchKnowledgeBase(store, lastUserMessage, {
      topK: routing.topK,
      gradeHint: lessonGrade,
      activeLessonTitle,
      activeChapter,
      includeUnconfirmed: false,
    });
    const ragMs = ragResult.ragMs ?? 0;

    const modePrompt =
      COMPACT_MODE_INSTRUCTIONS[modeStr] || COMPACT_MODE_INSTRUCTIONS.giai_tung_buoc;
    const addonText = trimmedAddon ? `\nHướng dẫn bổ sung: ${trimmedAddon}` : '';

    let ragSystemSection = '';
    if (ragResult.chunks.length > 0) {
      const formattedContext = ragResult.chunks
        .map(({ chunk }, idx) => {
          const pageTxt = chunk.pageNumber ? `Tr.${chunk.pageNumber}` : 'N/A';
          const tag = chunk.isCoreSgk ? 'SGK' : 'Tài liệu';
          const excerpt =
            chunk.content.length > routing.maxExcerptChars
              ? `${chunk.content.slice(0, routing.maxExcerptChars).trim()}...`
              : chunk.content;
          return `[Nguồn ${idx + 1} · ${tag} · Lớp ${chunk.grade ?? '?'} · ${chunk.book} · ${chunk.lesson || chunk.title} · ${pageTxt}]\n${excerpt}`;
        })
        .join('\n\n');

      ragSystemSection = `\n\nNGUỒN TÀI LIỆU ĐÃ TRUY XUẤT:\n${formattedContext}\n\nQUY TẮC NGUỒN: Ưu tiên định nghĩa/định lí/công thức từ [Nguồn 1..${ragResult.chunks.length}]; tách rõ "**Theo tài liệu nguồn**" và "**Giải thích thêm**" nếu cần; không bịa số trang hay tên sách ngoài nguồn.`;
    } else if (!hasAttachment) {
      ragSystemSection = `\n\nTRẠNG THÁI NGUỒN: Không có trích đoạn khớp trực tiếp. BẮT BUỘC mở đầu bằng nguyên văn:\n"${NO_SOURCE_FOUND_NOTICE}"\nSau đó mới giải thích theo kiến thức Toán THPT chuẩn xác.`;
    }

    const activeLessonBlock = activeLessonTitle
      ? `\nBài học đang mở: Lớp ${lessonGrade ?? '?'} · ${activeChapter || ''} · ${activeLessonTitle}`
      : '';

    const systemInstruction = `${COMPACT_BASE_SYSTEM_INSTRUCTION}\n\n${modePrompt}${addonText}${activeLessonBlock}${ragSystemSection}`;

    const contents = sanitizedMessages.map((m, idx) => {
      const isLastUser = idx === sanitizedMessages.length - 1 && m.role === 'user';
      const parts: Array<{ text: string } | { inlineData: { mimeType: string; data: string } }> = [];
      if (isLastUser && attachData && attachMime) {
        parts.push({
          inlineData: {
            mimeType: attachMime,
            data: attachData,
          },
        });
      }
      parts.push({ text: m.text });
      return { role: m.role, parts };
    });

    return {
      ok: true as const,
      cachedHit: null,
      routing,
      ragMs,
      qaCacheKey,
      contents,
      systemInstruction,
      ragResult,
    };
  }

  app.post('/api/ai/chat/stream', asyncHandler(async (req, res) => {
    const reqStart = Date.now();
    const prep = await prepareChatPayload(req);
    if (!prep.ok) {
      if ('retryAfterSec' in prep && prep.retryAfterSec) {
        res.setHeader('Retry-After', String(prep.retryAfterSec));
      }
      res.status(prep.status).json({ error: prep.error, code: prep.code });
      return;
    }

    res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
    res.setHeader('Cache-Control', 'no-cache, no-transform');
    res.setHeader('Connection', 'keep-alive');
    res.setHeader('X-Accel-Buffering', 'no');
    res.flushHeaders?.();

    const sendEvent = (event: string, data: unknown) => {
      if (res.writableEnded) return;
      res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
    };

    const controller = new AbortController();
    const onReqClose = () => {
      if (!res.writableEnded) {
        controller.abort();
      }
    };
    req.on('close', onReqClose);

    try {
      sendEvent('meta', {
        citations: prep.ragResult.citations,
        sourceUsed: prep.ragResult.sourceUsed,
        embeddingUsed: prep.ragResult.embeddingUsed,
        ragMs: prep.ragMs,
        model: prep.cachedHit ? prep.cachedHit.model : prep.routing.model,
        complexity: prep.routing.complexity,
        cached: Boolean(prep.cachedHit),
      });

      if (prep.cachedHit) {
        const ttftMs = Math.max(1, Date.now() - reqStart);
        sendEvent('chunk', { text: prep.cachedHit.reply });
        const totalMs = Math.max(ttftMs, Date.now() - reqStart);
        aiMetrics.recordChatRequest({
          isStream: true,
          cacheHit: true,
          ttftMs,
          totalMs,
        });
        sendEvent('done', {
          model: prep.cachedHit.model,
          totalMs,
          ttftMs,
          ragMs: prep.ragMs,
          cached: true,
        });
        res.end();
        return;
      }

      let ttftMs: number | undefined;
      const generated = await generateContentStreamWithFallback(
        {
          contents: prep.contents,
          systemInstruction: prep.systemInstruction,
          preferredModel: prep.routing.model,
          fallbackModel: prep.routing.fallbackModel,
          thinkingLevel: prep.routing.thinkingLevel,
          timeoutMs: prep.routing.timeoutMs,
          abortSignal: controller.signal,
        },
        (deltaText) => {
          if (ttftMs === undefined) {
            ttftMs = Date.now() - reqStart;
          }
          sendEvent('chunk', { text: deltaText });
        }
      );

      if (prep.qaCacheKey && generated.text.trim() && !controller.signal.aborted) {
        setCachedQaReply(prep.qaCacheKey, {
          reply: generated.text,
          model: generated.model,
          citations: prep.ragResult.citations,
          sourceUsed: prep.ragResult.sourceUsed,
          embeddingUsed: prep.ragResult.embeddingUsed,
        });
      }

      const totalMs = Date.now() - reqStart;
      aiMetrics.recordChatRequest({
        isStream: true,
        cacheHit: false,
        ttftMs: ttftMs ?? totalMs,
        totalMs,
      });

      sendEvent('done', {
        model: generated.model,
        totalMs,
        ttftMs: ttftMs ?? totalMs,
        ragMs: prep.ragMs,
        cached: false,
      });
      res.end();
    } catch (err: unknown) {
      if (controller.signal.aborted) {
        res.end();
        return;
      }
      console.error('Gemini Stream Error:', err);
      const classified = classifyGeminiError(err);
      sendEvent('error', {
        error: classified.friendlyMessage,
        status: classified.httpStatus,
      });
      res.end();
    } finally {
      req.off('close', onReqClose);
    }
  }));

  app.post('/api/ai/chat', asyncHandler(async (req, res) => {
    const reqStart = Date.now();
    const prep = await prepareChatPayload(req);
    if (!prep.ok) {
      if ('retryAfterSec' in prep && prep.retryAfterSec) {
        res.setHeader('Retry-After', String(prep.retryAfterSec));
      }
      res.status(prep.status).json({ error: prep.error, code: prep.code });
      return;
    }

    if (prep.cachedHit) {
      const totalMs = Date.now() - reqStart;
      aiMetrics.recordChatRequest({
        isStream: false,
        cacheHit: true,
        ttftMs: totalMs,
        totalMs,
      });
      res.json({
        reply: prep.cachedHit.reply,
        model: prep.cachedHit.model,
        citations: prep.cachedHit.citations,
        sourceUsed: prep.cachedHit.sourceUsed,
        embeddingUsed: prep.cachedHit.embeddingUsed,
        ragMs: prep.ragMs,
        totalMs,
        cached: true,
      });
      return;
    }

    try {
      const generated = await generateContentWithFallback({
        contents: prep.contents,
        systemInstruction: prep.systemInstruction,
        preferredModel: prep.routing.model,
        fallbackModel: prep.routing.fallbackModel,
        thinkingLevel: prep.routing.thinkingLevel,
        timeoutMs: prep.routing.timeoutMs,
      });

      if (prep.qaCacheKey && generated.text.trim()) {
        setCachedQaReply(prep.qaCacheKey, {
          reply: generated.text,
          model: generated.model,
          citations: prep.ragResult.citations,
          sourceUsed: prep.ragResult.sourceUsed,
          embeddingUsed: prep.ragResult.embeddingUsed,
        });
      }

      const totalMs = Date.now() - reqStart;
      aiMetrics.recordChatRequest({
        isStream: false,
        cacheHit: false,
        ttftMs: totalMs,
        totalMs,
      });

      res.json({
        reply: generated.text,
        model: generated.model,
        citations: prep.ragResult.citations,
        sourceUsed: prep.ragResult.sourceUsed,
        embeddingUsed: prep.ragResult.embeddingUsed,
        ragMs: prep.ragMs,
        totalMs,
        cached: false,
      });
    } catch (err: unknown) {
      console.error('Gemini API Error:', err);
      const classified = classifyGeminiError(err);
      res.status(classified.httpStatus).json({
        error: toFriendlyAiErrorMessage(err),
      });
    }
  }));

  // Ensure unknown /api routes always return JSON rather than SPA HTML
  app.use('/api', (_req, res) => {
    res.status(404).json({ error: 'API endpoint không tồn tại.' });
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const hmrDisabled = process.env.DISABLE_HMR === 'true';
    const vite = await createViteServer({
      plugins: hmrDisabled
        ? [
            {
              name: 'disable-vite-hmr-websocket',
              enforce: 'post',
              transform(code: string, id: string) {
                const normalizedId = id.replace(/\\/g, '/');
                if (
                  normalizedId.includes('/vite/dist/client/client.mjs') ||
                  normalizedId.endsWith('/@vite/client')
                ) {
                  return code
                    .replace(
                      'async connect(handlers) {',
                      'async connect(handlers) { return; /* HMR disabled: WebSocket connection skipped */'
                    )
                    .replace(
                      'await wsTransport.disconnect();',
                      'return; /* HMR disabled: disconnect skipped */'
                    )
                    .replace(
                      'wsTransport.send(data);',
                      'return; /* HMR disabled: transport send skipped */'
                    );
                }
                return null;
              },
            },
          ]
        : [],
      server: {
        middlewareMode: true,
        ws: { server: httpServer },
        allowedHosts: true,
        ...(hmrDisabled ? { hmr: false } : {}),
      },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(APP_ROOT, 'dist');
    const distAssetsPath = path.join(distPath, 'assets');
    const distIndexPath = path.join(distPath, 'index.html');
    if (fs.existsSync(distAssetsPath)) {
      app.use('/assets', express.static(distAssetsPath, { maxAge: '1y', immutable: true }));
    }
    app.use(express.static(distPath));
    app.get('*', (req, res) => {
      const ext = path.extname(req.path).toLowerCase();
      if (
        req.path.startsWith('/assets/') ||
        req.path.startsWith('/src/') ||
        (ext && ext !== '.html')
      ) {
        res.status(404).type('text/plain').send('Tài nguyên không tồn tại.');
        return;
      }
      if (!fs.existsSync(distIndexPath)) {
        res.status(503).send('Ứng dụng đang khởi tạo bản dựng. Vui lòng tải lại sau ít giây.');
        return;
      }
      res.sendFile(distIndexPath);
    });
  }

  // Global Express error middleware so JSON/Multer errors never crash responses
  app.use((err: unknown, _req: express.Request, res: express.Response, _next: express.NextFunction) => {
    const errObj = err as { status?: number; type?: string; message?: string } | null;
    const status =
      errObj && typeof errObj.status === 'number' && errObj.status >= 400 && errObj.status < 600
        ? errObj.status
        : errObj?.type === 'entity.parse.failed'
          ? 400
          : errObj?.type === 'entity.too.large'
            ? 413
            : 500;
    const message =
      status === 400
        ? 'Dữ liệu JSON gửi lên không hợp lệ.'
        : status === 413
          ? 'Dữ liệu gửi lên vượt quá giới hạn cho phép.'
          : err instanceof Error
            ? err.message
            : 'Lỗi xử lý máy chủ.';
    console.error('Express error:', err);
    if (!res.headersSent) {
      res.status(status).json({ error: message });
    }
  });

  httpServer.listen(PORT, '0.0.0.0', () => {
    console.log(`Toán học Vippro server running on http://0.0.0.0:${PORT}`);
    // Initialize knowledge store & warm vector embeddings asynchronously after listening
    void getKnowledgeStore()
      .then(() => {
        warmEmbeddingsInBackground();
      })
      .catch((err) => {
        console.error('Knowledge store background init failed:', err);
      });
  });
}

process.on('unhandledRejection', (reason) => {
  console.error('Unhandled Promise Rejection:', reason);
});

startServer().catch((err) => {
  console.error('Fatal server startup error:', err);
  process.exit(1);
});
