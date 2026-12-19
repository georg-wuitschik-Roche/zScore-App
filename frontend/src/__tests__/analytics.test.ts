import { afterEach, describe, expect, it, vi } from 'vitest';
import { usageData } from '../data/analytics';
import { useFilterStore, type FilterState } from '../stores/filterStore';
import type { Row } from '../data/types';

const marker = 'LOCAL_ONLY_9387';
const builtIn: FilterState = {
  ...useFilterStore.getInitialState(),
  isFullDataLoaded: true,
  dataset: [{ Catalyst: 'Published catalyst' } as Row],
  dropdownIndex: {
    'Published reaction': {
      reactant_availability: ['Catalyst'],
      fg_all_options: ['Group A', 'Group B'],
      fg_b_conditioned: {},
    },
  },
  reactionTypes: ['Published reaction'],
  reactantTypes: ['Catalyst'],
  fgA: ['Group A'],
  fgB: ['Group B'],
  crossFilterSelections: { Catalyst: ['Published catalyst'] },
  activeVersion: 'v1',
  availableVersions: [{ id: 'v1', label: 'v1', parquet: '/v1.parquet', index: '/v1.json' }],
};

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
});

describe('analytics boundary', () => {
  it('sends only known built-in selections, even when restoring untrusted links', () => {
    const event = { name: 'filters', control: 'fgA' } as const;
    expect(usageData(event, builtIn, false)).toMatchObject({
      mode: 'builtin', control: 'fgA', reactionTypes: 'Published reaction',
      reactantTypes: 'Catalyst', fgA: 'Group A', fgB: 'Group B',
      crossFilter: '[["Catalyst","Published catalyst"]]',
    });
    const injected = {
      ...builtIn, reactionTypes: [marker], reactantTypes: [marker], fgA: [marker], fgB: [marker],
      crossFilterSelections: { Catalyst: [marker] }, comparisonMode: true, comparisonVersion: marker,
      activeVersion: marker, activeTab: marker as FilterState['activeTab'], minEln: 13000,
    };
    const output = JSON.stringify(usageData(event, injected, false));
    expect(output).not.toContain(marker);
    expect(output).not.toContain('13000');
  });

  it.each(['replace', 'combine'] as const)('keeps %s mode events free of all selections', (uploadMode) => {
    const state = {
      ...builtIn, uploadedDataset: [{ ELN_ID: marker } as Row], uploadMode,
      uploadFileName: marker, uploadError: marker, loadError: marker,
    };
    const report = usageData({ name: 'failure', code: 'chart' }, state, false);
    expect(JSON.parse(JSON.stringify(report))).toEqual({
      mode: uploadMode, tab: builtIn.activeTab, code: 'chart',
      comparison: false, split: false, tutorial: false,
    });
    const filters = usageData({ name: 'filters', control: 'fgB' }, state, false);
    expect(JSON.parse(JSON.stringify(filters))).toEqual({
      mode: uploadMode, tab: builtIn.activeTab, control: 'fgB',
      comparison: false, split: false, tutorial: false,
    });
  });

  it('rechecks privacy after debounce and after removal, and never forwards an exception', async () => {
    vi.resetModules();
    vi.useFakeTimers();
    vi.stubEnv('PROD', true);
    vi.stubGlobal('window', new EventTarget());
    vi.stubGlobal('document', { referrer: 'https://pubs.acs.org/' + marker });
    const location = { origin: 'https://georg-wuitschik-roche.github.io', pathname: '/zScore-App/', hash: '#' + marker };
    vi.stubGlobal('location', location);
    const send = vi.fn<typeof fetch>().mockResolvedValue(new Response());
    vi.stubGlobal('fetch', send);
    const analytics = await import('../data/analytics');
    const { markUploadPrivate } = await import('../data/uploadPrivacy');
    const { saveUpload } = await import('../data/uploadStorage');
    const { useFilterStore: store } = await import('../stores/filterStore');
    store.setState(builtIn);
    vi.stubGlobal('location', { ...location, origin: 'http://localhost:4200' });
    analytics.startAnalytics();
    expect(send).not.toHaveBeenCalled();
    vi.stubGlobal('location', location);
    analytics.startAnalytics();
    store.setState({ minEln: 8 });
    store.setState({ reactionTypes: [...builtIn.reactionTypes] });
    vi.advanceTimersByTime(500);
    const events = () => send.mock.calls.map(([, options]) => JSON.parse(String(options?.body)));
    expect(events()[0]).toMatchObject({ name: 'visit', referrer: 'pubs.acs.org' });
    expect(events()[1]).toMatchObject({ name: 'filters', data: { minEln: 8, control: 'minEln' } });
    store.setState({ fgA: [marker] });
    markUploadPrivate();
    store.setState({ uploadedDataset: [{ ELN_ID: marker } as Row], uploadFileName: marker });
    store.setState({ uploadedDataset: null, uploadFileName: null });
    vi.advanceTimersByTime(500);
    window.dispatchEvent(Object.assign(new Event('error'), { message: marker, error: new Error(marker) }));
    vi.stubGlobal('localStorage', { setItem() { throw new Error(marker); } });
    expect(saveUpload([{ ELN_ID: marker } as Row], marker, 'replace')).toBe(false);
    analytics.track({ name: 'no_results' });
    expect(events().slice(2).map(({ name, data }) => [name, data.mode])).toEqual([
      ['filters', 'protected'], ['failure', 'protected'], ['failure', 'protected'],
    ]);
    expect(events().at(-1).data.code).toBe('storage');
    expect(JSON.stringify(events().slice(2))).not.toContain('Published');
    expect(JSON.stringify(send.mock.calls)).not.toContain(marker);
    for (const [, options] of send.mock.calls) {
      expect(options).toMatchObject({ credentials: 'omit', referrerPolicy: 'no-referrer', redirect: 'error' });
    }
  });
});
