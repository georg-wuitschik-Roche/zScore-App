/**
 * localStorage persistence for uploaded datasets.
 *
 * Stores uploaded CSV data so it survives page refresh.
 * Handles QuotaExceededError gracefully (returns false on failure).
 */

import type { Row, UploadMode } from './types';
import { markUploadPrivate, UPLOAD_STORAGE_KEY } from './uploadPrivacy';

export const UPLOAD_STORAGE_FAILED = 'zscore:upload-storage-failed';

interface StoredUpload {
  rows: Row[];
  fileName: string;
  mode: UploadMode;
  timestamp: number;
}

/** Save upload to localStorage. Returns true on success, false if quota exceeded or unavailable. */
export function saveUpload(rows: Row[], fileName: string, mode: UploadMode): boolean {
  markUploadPrivate();
  try {
    const data: StoredUpload = { rows, fileName, mode, timestamp: Date.now() };
    localStorage.setItem(UPLOAD_STORAGE_KEY, JSON.stringify(data));
    return true;
  } catch {
    // Only report a fixed failure category, never the file, its size or the error.
    if (typeof window !== 'undefined') window.dispatchEvent(new Event(UPLOAD_STORAGE_FAILED));
    return false;
  }
}

/** Load persisted upload. Returns null if missing or corrupted. */
export function loadUpload(): StoredUpload | null {
  let raw: string | null;
  try {
    raw = localStorage.getItem(UPLOAD_STORAGE_KEY);
  } catch {
    return null;
  }
  if (raw === null) return null;
  markUploadPrivate();
  try {
    const data = JSON.parse(raw) as StoredUpload;
    if (Array.isArray(data?.rows) && typeof data.fileName === 'string' && data.fileName &&
        (data.mode === 'replace' || data.mode === 'combine')) return data;
  } catch {
    // Discard malformed JSON in the same way as incomplete records.
  }
  clearUpload();
  return null;
}

/** Clear persisted upload from localStorage. */
export function clearUpload(): void {
  try {
    localStorage.removeItem(UPLOAD_STORAGE_KEY);
  } catch {
    // Storage may be blocked. Still allow clearing the in-memory dataset.
  }
}
