import { afterEach, describe, expect, it, vi } from 'vitest';
import { parseCSVText } from '../data/loader';
import { buildCSVTemplate } from '../data/csvTemplate';
import { createBoxplotConfig } from '../plots/boxplot';
import { createViolinConfig } from '../plots/violin';
import { createHeatmapConfig } from '../plots/heatmap';

describe('upload privacy', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.resetModules();
  });

  it('guards restored data before the first page view, even for an old or malformed upload', async () => {
    const storage = { 'zscore-upload': 'old value' };
    vi.stubGlobal('window', { localStorage: storage });
    const { isUploadPrivate } = await import('../data/uploadPrivacy');
    expect(isUploadPrivate()).toBe(true);
  });

  it('keeps the document private after a failed save and subsequent data removal', async () => {
    const { isUploadPrivate, subscribeUploadPrivacy } = await import('../data/uploadPrivacy');
    const { saveUpload, clearUpload, UPLOAD_STORAGE_FAILED } = await import('../data/uploadStorage');
    const changed = vi.fn();
    const unsubscribe = subscribeUploadPrivacy(changed);
    expect(isUploadPrivate()).toBe(false);
    const dispatchEvent = vi.fn();
    vi.stubGlobal('window', { dispatchEvent });
    vi.stubGlobal('localStorage', {
      setItem: () => { throw new Error('quota exceeded'); },
      removeItem: vi.fn(),
    });
    expect(saveUpload([], 'test.csv', 'combine')).toBe(false);
    expect(dispatchEvent).toHaveBeenCalledOnce();
    const [event] = dispatchEvent.mock.calls[0];
    expect(event.type).toBe(UPLOAD_STORAGE_FAILED);
    expect(event.detail).toBeUndefined();
    clearUpload();
    expect(changed).toHaveBeenCalledOnce();
    expect(isUploadPrivate()).toBe(true);
    unsubscribe();
  });

  it('handles blocked storage even while discarding a corrupt upload', async () => {
    const { loadUpload, clearUpload } = await import('../data/uploadStorage');
    const denied = () => { throw new Error('storage blocked'); };
    vi.stubGlobal('localStorage', { getItem: denied, removeItem: denied });
    expect(loadUpload()).toBeNull();
    expect(clearUpload).not.toThrow();
    vi.stubGlobal('localStorage', { getItem: () => 'broken JSON', removeItem: denied });
    expect(loadUpload()).toBeNull();
    const { isUploadPrivate } = await import('../data/uploadPrivacy');
    expect(isUploadPrivate()).toBe(true);
  });

  it('renders data-derived Plotly labels as text while keeping raw filter keys', async () => {
    const [row] = await parseCSVText(buildCSVTemplate());
    row.Catalyst = '<a href="https://example.invalid/private">click</a>';
    row.Ligand = '<span style="fill:url(https://example.invalid/private)">example</span>';
    for (const buildConfig of [createViolinConfig, createBoxplotConfig]) {
      const { layout } = buildConfig([row], ['Catalyst']);
      expect(layout.yaxis?.tickvals).toEqual([row.Catalyst]);
      expect(layout.yaxis?.ticktext?.[0]).toContain('&lt;a');
      expect(layout.yaxis?.ticktext?.[0]).not.toContain('<a ');
    }
    const { data } = createHeatmapConfig([row], ['Catalyst', 'Ligand']);
    expect(data[0]).toMatchObject({
      x: [expect.stringContaining('&lt;span')],
      y: [expect.stringContaining('&lt;a')],
    });
  });
});
