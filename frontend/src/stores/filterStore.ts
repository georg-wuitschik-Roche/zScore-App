/**
 * Zustand store for all filter state + dataset.
 *
 * This replaces Dash's dcc.Store components and callback state management.
 * All filter changes are synchronous and trigger React re-renders via useMemo.
 */

import { create } from 'zustand';
import type { Row, DropdownIndex, SplitSelector, TabId, VersionInfo, UploadMode, CatalystFilterMode } from '../data/types';
import { DEFAULTS, REQUIRED_COLUMNS, isTabId } from '../data/types';
import {
  fetchDropdownIndex,
  fetchParquetBuffer,
  parseDataset,
  parseCSVText,
  fetchVersionsManifest,
} from '../data/loader';
import { saveUpload, loadUpload, clearUpload as clearStoredUpload } from '../data/uploadStorage';
import { markUploadPrivate } from '../data/uploadPrivacy';
import { ASPECT_RATIOS, FONT_SCALES, type ExportSettings } from '../plots/export';


export interface FilterState {
  // Data
  dataset: Row[];
  uploadedDataset: Row[] | null;
  isFullDataLoaded: boolean;
  dropdownIndex: DropdownIndex | null;
  loadError: string | null;
  datasetCache: Record<string, { rows: Row[]; index: DropdownIndex }>;

  // Version management
  availableVersions: VersionInfo[];
  activeVersion: string;
  isLoadingVersion: boolean;

  // Upload mode
  uploadMode: UploadMode;

  // Filter controls
  reactionTypes: string[];
  reactantTypes: string[];
  fgA: string[];
  fgB: string[];
  copperFilter: CatalystFilterMode;
  precomplexedFilter: CatalystFilterMode;
  excludeScaleup: boolean;
  includeNullCategories: boolean;
  minEln: number;
  topnZscore: number;
  maxComponents: number;

  // Split mode
  splitSelector: SplitSelector | null;

  // Cross-filter (split-panel interactive filtering)
  crossFilterSelections: Record<string, string[]>;
  crossFilterOrder: string[];

  // Version comparison
  comparisonMode: boolean;
  comparisonVersion: string | null; // null = auto (previous version)

  // UI state
  activeTab: TabId;
  presentationMode: boolean;
  optionsPanelOpen: boolean;
  showElnLegend: boolean;
  theme: 'light' | 'dark';
  themePreference: 'light' | 'dark' | 'auto';
  uploadError: string | null;
  uploadFileName: string | null;

  // Image export preferences (apply to the exported file only, not the screen).
  // Grouped rather than flattened: they are always read together, and this is
  // the exact shape exportPlots() takes.
  exportSettings: ExportSettings;

  // Actions
  setReactionTypes: (types: string[]) => void;
  setReactantTypes: (types: string[]) => void;
  setFgA: (fgs: string[]) => void;
  setFgB: (fgs: string[]) => void;
  setCopperFilter: (val: CatalystFilterMode) => void;
  setPrecomplexedFilter: (val: CatalystFilterMode) => void;
  setExcludeScaleup: (val: boolean) => void;
  setIncludeNullCategories: (val: boolean) => void;
  setMinEln: (val: number) => void;
  setTopnZscore: (val: number) => void;
  setMaxComponents: (val: number) => void;
  setSplitSelector: (selector: SplitSelector | null) => void;
  toggleCrossFilterValue: (panel: string, value: string, multi: boolean) => void;
  clearCrossFilters: () => void;
  setActiveTab: (tab: TabId) => void;
  togglePresentationMode: () => void;
  toggleOptionsPanel: () => void;
  toggleElnLegend: () => void;
  /** Patch one or more export settings; unspecified keys keep their value. */
  setExportSettings: (patch: Partial<ExportSettings>) => void;
  resetFilters: () => void;
  clearUploadError: () => void;
  loadDataset: () => Promise<void>;
  uploadCSV: (text: string, fileName?: string, mode?: UploadMode) => Promise<void>;
  switchVersion: (versionId: string) => Promise<void>;
  setUploadMode: (mode: UploadMode) => void;
  clearUploadData: () => void;
  setTheme: (theme: 'light' | 'dark' | 'auto') => void;
  setComparisonMode: (on: boolean) => void;
  setComparisonVersion: (versionId: string | null) => void;
  resetOptions: () => void;

  // Bulk update (for URL state restoration)
  setFilters: (partial: Partial<FilterState>) => void;
}

/** Fetch, parse, and cache a single dataset version. Returns the cached entry. */
async function fetchAndCacheVersion(
  version: VersionInfo,
  set: (partial: Partial<FilterState> | ((s: FilterState) => Partial<FilterState>)) => void,
  get: () => FilterState,
): Promise<{ rows: Row[]; index: DropdownIndex }> {
  const existing = get().datasetCache[version.id];
  if (existing) return existing;

  const [index, buffer] = await Promise.all([
    fetchDropdownIndex(version.index),
    fetchParquetBuffer(version.parquet),
  ]);
  const rows = await parseDataset(buffer);
  const entry = { rows, index };
  set((s) => ({ datasetCache: { ...s.datasetCache, [version.id]: entry } }));
  return entry;
}

function getSystemTheme(): 'light' | 'dark' {
  return typeof window !== 'undefined' && window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function resolveTheme(pref: 'light' | 'dark' | 'auto'): 'light' | 'dark' {
  return pref === 'auto' ? getSystemTheme() : pref;
}

/** localStorage is absent under SSR and can throw when storage is blocked. */
function readStored(key: string): string | null {
  try { return localStorage.getItem(key); } catch { return null; }
}

function writeStored(key: string, value: string) {
  try { localStorage.setItem(key, value); } catch { /* ignore */ }
}

/** Narrow a persisted value back to one of the offered options. */
function pickStored<T>(options: readonly { value: T }[], stored: unknown, fallback: T): T {
  return options.some((o) => o.value === stored) ? (stored as T) : fallback;
}

const storedThemePref = (readStored('zscore-theme') as 'light' | 'dark' | 'auto' | null) || 'auto';
const storedTab = readStored('zscore-tab');
const initialTab: TabId = storedTab && isTabId(storedTab) ? storedTab : 'violin';
const storedElnLegend = readStored('zscore-eln-legend');
const initialElnLegend = storedElnLegend !== null ? storedElnLegend !== '0' : true;

const EXPORT_SETTINGS_KEY = 'zscore-export-settings';

/** Every field is validated against the options actually on offer — an
 *  unrecognised value would leave no pill highlighted in the export dialog. */
function readExportSettings(): ExportSettings {
  let stored: Partial<ExportSettings> = {};
  try {
    stored = JSON.parse(readStored(EXPORT_SETTINGS_KEY) ?? '{}') as Partial<ExportSettings>;
  } catch { /* malformed — fall through to defaults */ }
  return {
    format: stored.format === 'svg' ? 'svg' : 'png',
    aspectRatio: pickStored(ASPECT_RATIOS, stored.aspectRatio, 'auto'),
    fontScale: pickStored(FONT_SCALES, stored.fontScale, 1),
  };
}

export const useFilterStore = create<FilterState>((set, get) => ({
  // Data
  dataset: [],
  uploadedDataset: null,
  isFullDataLoaded: false,
  dropdownIndex: null,
  loadError: null,
  datasetCache: {},

  // Version management
  availableVersions: [],
  activeVersion: '',
  isLoadingVersion: false,

  // Upload mode & persistence
  uploadMode: 'replace',

  // Default filter values
  reactionTypes: DEFAULTS.reactionTypes,
  reactantTypes: DEFAULTS.reactantTypes,
  fgA: DEFAULTS.fgA,
  fgB: DEFAULTS.fgB,
  copperFilter: DEFAULTS.copperFilter,
  precomplexedFilter: DEFAULTS.precomplexedFilter,
  excludeScaleup: DEFAULTS.excludeScaleup,
  includeNullCategories: DEFAULTS.includeNullCategories,
  minEln: DEFAULTS.minEln,
  topnZscore: DEFAULTS.topnZscore,
  maxComponents: DEFAULTS.maxComponents,

  // Version comparison
  comparisonMode: false,
  comparisonVersion: null,

  // Split mode
  splitSelector: null,
  crossFilterSelections: {},
  crossFilterOrder: [],

  // UI state
  activeTab: initialTab,
  presentationMode: false,
  optionsPanelOpen: false,
  showElnLegend: initialElnLegend,
  themePreference: storedThemePref,
  theme: resolveTheme(storedThemePref),
  uploadError: null,
  uploadFileName: null,

  // Image export preferences
  exportSettings: readExportSettings(),

  // Actions
  setReactionTypes: (types) =>
    set((s) => ({
      reactionTypes: types,
      fgA: [],
      fgB: [],
      crossFilterSelections: {}, crossFilterOrder: [],
      // Auto-clear split if it was on reactionTypes (now <2) or fgA/fgB (just emptied)
      splitSelector:
        (s.splitSelector === 'reactionTypes' && types.length < 2) ||
        s.splitSelector === 'fgA' ||
        s.splitSelector === 'fgB'
          ? null
          : s.splitSelector,
    })),
  setReactantTypes: (types) =>
    set((s) => {
      // Auto-enable split on the <2 → 2+ transition. Once the user picks Combined
      // (split null with 2+ already selected), adding more types stays combined.
      // Reactant types only — the other selectors keep their explicit toggle.
      const autoSplit =
        s.splitSelector === null && s.reactantTypes.length < 2 && types.length >= 2;
      const clearSplit = s.splitSelector === 'reactantTypes' && types.length < 2;
      return {
        reactantTypes: types,
        crossFilterSelections: {}, crossFilterOrder: [],
        splitSelector: autoSplit ? 'reactantTypes' : clearSplit ? null : s.splitSelector,
      };
    }),
  setFgA: (fgs) =>
    set((s) => ({
      fgA: fgs,
      splitSelector:
        s.splitSelector === 'fgA' && fgs.length < 2 ? null : s.splitSelector,
    })),
  setFgB: (fgs) =>
    set((s) => ({
      fgB: fgs,
      splitSelector:
        s.splitSelector === 'fgB' && fgs.length < 2 ? null : s.splitSelector,
    })),
  setCopperFilter: (val) => set({ copperFilter: val }),
  setPrecomplexedFilter: (val) => set({ precomplexedFilter: val }),
  setExcludeScaleup: (val) => set({ excludeScaleup: val }),
  setIncludeNullCategories: (val) => set({ includeNullCategories: val }),
  setMinEln: (val) => set({ minEln: val }),
  setTopnZscore: (val) => set({ topnZscore: val }),
  setMaxComponents: (val) => set({ maxComponents: val }),
  setSplitSelector: (selector) => set({ splitSelector: selector, crossFilterSelections: {}, crossFilterOrder: [] }),
  toggleCrossFilterValue: (panel, value, multi) =>
    set((s) => {
      const prev = s.crossFilterSelections[panel] ?? [];
      let next: string[];
      if (multi) {
        next = prev.includes(value) ? prev.filter((v) => v !== value) : [...prev, value];
      } else {
        next = prev.length === 1 && prev[0] === value ? [] : [value];
      }
      const selections = { ...s.crossFilterSelections };
      if (next.length === 0) {
        delete selections[panel];
      } else {
        selections[panel] = next;
      }
      const order = next.length === 0
        ? s.crossFilterOrder.filter((p) => p !== panel)
        : s.crossFilterOrder.includes(panel) ? s.crossFilterOrder : [...s.crossFilterOrder, panel];
      return { crossFilterSelections: selections, crossFilterOrder: order };
    }),
  clearCrossFilters: () => set({ crossFilterSelections: {}, crossFilterOrder: [] }),
  setActiveTab: (tab) => {
    if (tab === get().activeTab) return;
    writeStored('zscore-tab', tab);
    set({ activeTab: tab });
  },
  togglePresentationMode: () =>
    set((s) => ({ presentationMode: !s.presentationMode })),
  toggleOptionsPanel: () =>
    set((s) => ({ optionsPanelOpen: !s.optionsPanelOpen })),
  toggleElnLegend: () => {
    const next = !get().showElnLegend;
    writeStored('zscore-eln-legend', next ? '1' : '0');
    set({ showElnLegend: next });
  },
  setExportSettings: (patch) => {
    const next = { ...get().exportSettings, ...patch };
    writeStored(EXPORT_SETTINGS_KEY, JSON.stringify(next));
    set({ exportSettings: next });
  },

  setTheme: (pref) => {
    const resolved = resolveTheme(pref);
    document.documentElement.setAttribute('data-theme', resolved);
    writeStored('zscore-theme', pref);
    set({ themePreference: pref, theme: resolved });
  },

  resetFilters: () => {
    clearStoredUpload();
    set({
      ...DEFAULTS,
      splitSelector: null,
      crossFilterSelections: {}, crossFilterOrder: [],
      activeTab: initialTab,
      uploadedDataset: null,
      uploadFileName: null,
      uploadMode: 'replace',
      comparisonMode: false,
      comparisonVersion: null,
        });
  },

  loadDataset: async () => {
    set({ loadError: null });

    // Discover available dataset versions
    const manifest = await fetchVersionsManifest();
    const latest = manifest.versions.find((v) => v.id === manifest.latest) ?? manifest.versions[0];
    set({ availableVersions: manifest.versions, activeVersion: latest.id });

    // Phase 1+2: Fetch dropdown index + parquet, cache, and activate
    try {
      const entry = await fetchAndCacheVersion(latest, set, get);
      set({ dataset: entry.rows, dropdownIndex: entry.index, isFullDataLoaded: true });
    } catch (e) {
      set({
        loadError: e instanceof Error ? e.message : 'Failed to load dataset',
      });
    }

    // Phase 3: Preload remaining dataset versions in the background
    for (const version of manifest.versions) {
      if (version.id !== latest.id) {
        fetchAndCacheVersion(version, set, get).catch(() => {/* preload failure is non-critical */});
      }
    }

    // Phase 4: Restore persisted upload from localStorage
    const stored = loadUpload();
    if (stored) {
      set({
        uploadedDataset: stored.rows,
        uploadFileName: stored.fileName,
        uploadMode: stored.mode,
      });
    }
  },

  uploadCSV: async (text, fileName, mode) => {
    markUploadPrivate();
    const uploadMode = mode ?? get().uploadMode;
    try {
      const rows = await parseCSVText(text);
      if (rows.length === 0) {
        set({ uploadError: 'The uploaded file contains no data rows.' });
        return;
      }

      const columns = Object.keys(rows[0]);
      const missing = REQUIRED_COLUMNS.filter((c) => !columns.includes(c));
      if (missing.length > 0) {
        set({ uploadError: `Missing required columns: ${missing.join(', ')}` });
        return;
      }

      // Check z-Score has numeric values
      const hasNumericZScore = rows.some((r) => {
        const z = r['z-Score'];
        return z !== null && z !== undefined && !isNaN(Number(z));
      });
      if (!hasNumericZScore) {
        set({ uploadError: 'Column "z-Score" contains no valid numeric values.' });
        return;
      }

      // Prefix ELN IDs with upload_ to avoid collisions when combining
      if (uploadMode === 'combine') {
        for (const row of rows) {
          if (row.ELN_ID && !row.ELN_ID.startsWith('upload_')) {
            row.ELN_ID = `upload_${row.ELN_ID}`;
          }
        }
      }

      const name = fileName ?? null;
      saveUpload(rows, name ?? 'upload.csv', uploadMode);
      set({
        uploadedDataset: rows,
        uploadError: null,
        uploadFileName: name,
      });
    } catch {
      set({ uploadError: 'Failed to parse CSV file. Check the format and encoding.' });
    }
  },

  switchVersion: async (versionId) => {
    const { availableVersions } = get();
    const version = availableVersions.find((v) => v.id === versionId);
    if (!version) return;

    const isCached = !!get().datasetCache[versionId];
    if (!isCached) set({ isLoadingVersion: true, loadError: null });

    try {
      const entry = await fetchAndCacheVersion(version, set, get);
      set({
        dataset: entry.rows,
        dropdownIndex: entry.index,
        isFullDataLoaded: true,
        activeVersion: versionId,
        isLoadingVersion: false,
        comparisonVersion: null,
      });
    } catch (e) {
      set({
        loadError: e instanceof Error ? e.message : 'Failed to load dataset version',
        isLoadingVersion: false,
      });
    }
  },

  setUploadMode: (mode) => {
    const { uploadMode: prev, uploadedDataset } = get();
    if (mode === prev) return;
    // Re-prefix ELN IDs when switching modes on existing upload
    if (uploadedDataset) {
      const rows = uploadedDataset.map((row) => {
        if (mode === 'combine' && row.ELN_ID && !row.ELN_ID.startsWith('upload_')) {
          return { ...row, ELN_ID: `upload_${row.ELN_ID}` };
        }
        if (mode === 'replace' && row.ELN_ID?.startsWith('upload_')) {
          return { ...row, ELN_ID: row.ELN_ID.slice(7) };
        }
        return row;
      });
      saveUpload(rows, get().uploadFileName ?? 'upload.csv', mode);
      set({ uploadMode: mode, uploadedDataset: rows });
    } else {
      set({ uploadMode: mode });
    }
  },

  clearUploadData: () => {
    clearStoredUpload();
    set({
      uploadedDataset: null,
      uploadFileName: null,
        });
  },

  resetOptions: () =>
    set({
      minEln: DEFAULTS.minEln,
      topnZscore: DEFAULTS.topnZscore,
      maxComponents: DEFAULTS.maxComponents,
      copperFilter: DEFAULTS.copperFilter,
      precomplexedFilter: DEFAULTS.precomplexedFilter,
      excludeScaleup: DEFAULTS.excludeScaleup,
      includeNullCategories: DEFAULTS.includeNullCategories,
    }),

  setComparisonMode: (on) => set({ comparisonMode: on }),
  setComparisonVersion: (versionId) => set({ comparisonVersion: versionId }),

  clearUploadError: () => set({ uploadError: null }),

  // Bulk update — bypasses the setters, so callers that change reactantTypes must
  // pass splitSelector too rather than relying on the auto-split policy above.
  setFilters: (partial) => set(partial),
}));
