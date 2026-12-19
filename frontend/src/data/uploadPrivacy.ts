export const UPLOAD_STORAGE_KEY = 'zscore-upload';

// Check before the first page view. Restoring the rows happens later, after
// the built-in data loads, and reading a large CSV twice would block startup.
function hasSavedUpload(): boolean {
  try {
    return typeof window !== 'undefined' && UPLOAD_STORAGE_KEY in window.localStorage;
  } catch {
    // Blocked storage cannot restore any rows. New files are guarded on selection.
    return false;
  }
}

// Clearing a file can leave its labels in filters, history or pending callbacks.
// Only a fresh document without a saved upload can publish selections again.
let privateUpload = hasSavedUpload();
const listeners = new Set<() => void>();

export function isUploadPrivate(): boolean {
  return privateUpload;
}

export function markUploadPrivate(): void {
  if (privateUpload) return;
  privateUpload = true;
  for (const listener of listeners) listener();
}

export function subscribeUploadPrivacy(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}
