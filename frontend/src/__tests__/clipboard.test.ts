import { afterEach, expect, it, vi } from 'vitest';
import { copyText } from '../data/clipboard';

afterEach(() => vi.unstubAllGlobals());

it('uses the clipboard API without creating a textarea when allowed', async () => {
  const writeText = vi.fn().mockResolvedValue(undefined);
  vi.stubGlobal('navigator', { clipboard: { writeText } });
  await expect(copyText('example')).resolves.toBe(true);
  expect(writeText).toHaveBeenCalledWith('example');
});

it.each([true, false, 'throws'] as const)('restores the selection after fallback copy (%s)', async (outcome) => {
  vi.stubGlobal('navigator', { clipboard: { writeText: vi.fn().mockRejectedValue(new Error('denied')) } });
  const textarea = { value: '', style: {}, setAttribute: vi.fn(), select: vi.fn() };
  const previous = {};
  const selection = { rangeCount: 1, getRangeAt: () => previous, removeAllRanges: vi.fn(), addRange: vi.fn() };
  const body = { appendChild: vi.fn(), removeChild: vi.fn() };
  const execCommand = vi.fn(() => {
    if (outcome === 'throws') throw new Error('blocked');
    return outcome;
  });
  vi.stubGlobal('document', {
    body, createElement: () => textarea, getSelection: () => selection, execCommand,
  });

  await expect(copyText('example')).resolves.toBe(outcome === true);
  expect(textarea.value).toBe('example');
  expect(textarea.select).toHaveBeenCalledOnce();
  expect(execCommand).toHaveBeenCalledWith('copy');
  expect(body.removeChild).toHaveBeenCalledWith(textarea);
  expect(selection.removeAllRanges).toHaveBeenCalledOnce();
  expect(selection.addRange).toHaveBeenCalledWith(previous);
});
