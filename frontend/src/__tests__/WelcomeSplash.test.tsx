import { StrictMode } from 'react';
import { act, fireEvent, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { WELCOME_SEQUENCE, WelcomeSplash } from '../components/WelcomeSplash';

describe('Cinematic CIF WelcomeSplash', () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it('renders CIF branding, central causal network, minimal tagline, and Data -> Inference -> Causality -> Trust -> Impact sequence without capability clutter', () => {
    const onComplete = vi.fn();
    render(<WelcomeSplash onComplete={onComplete} />);

    expect(screen.getByRole('dialog', { name: /Causal Intelligence Framework Welcome/i })).toBeInTheDocument();
    expect(screen.getByRole('heading', { level: 1, name: 'KARANBODH' })).toBeInTheDocument();
    expect(screen.getByText('CIF — Causal Intelligence Framework')).toBeInTheDocument();
    expect(screen.getByText('Decision Science Platform')).toBeInTheDocument();
    expect(screen.getByText('Beyond prediction. Towards causality.')).toBeInTheDocument();
    expect(screen.getByRole('progressbar', { name: /Welcome sequence progress/i })).toBeInTheDocument();

    for (const step of WELCOME_SEQUENCE) {
      expect(screen.getByText(step)).toBeInTheDocument();
    }
    expect(screen.getByRole('button', { name: /Skip welcome animation/i })).toBeInTheDocument();

    // Verify surrounding capability lists were removed
    expect(screen.queryByText('Quality & Provenance')).not.toBeInTheDocument();
    expect(screen.queryByText('Evidence-Gated Trust')).not.toBeInTheDocument();
  });

  it('dismisses immediately when the user clicks Skip', async () => {
    const user = userEvent.setup();
    const onComplete = vi.fn();
    render(<WelcomeSplash onComplete={onComplete} />);

    await user.click(screen.getByRole('button', { name: /Skip welcome animation/i }));
    expect(onComplete).toHaveBeenCalledTimes(1);
  });

  it('dismisses immediately when the user presses Escape', () => {
    const onComplete = vi.fn();
    render(<WelcomeSplash onComplete={onComplete} />);

    fireEvent.keyDown(window, { key: 'Escape' });
    expect(onComplete).toHaveBeenCalledTimes(1);
  });

  it('progresses through all 5 conceptual steps and completes automatically within 2-3 seconds', () => {
    vi.useFakeTimers();
    const onComplete = vi.fn();
    render(<WelcomeSplash onComplete={onComplete} durationMs={2600} />);

    expect(onComplete).not.toHaveBeenCalled();

    act(() => {
      vi.advanceTimersByTime(2600);
    });
    // Fade-out transition completes after 340ms
    act(() => {
      vi.advanceTimersByTime(400);
    });

    expect(onComplete).toHaveBeenCalledTimes(1);
  });

  it('respects reduced-motion preference with a static accessible alternative', () => {
    const onComplete = vi.fn();
    render(<WelcomeSplash onComplete={onComplete} forceReducedMotion />);

    const dialog = screen.getByRole('dialog', { name: /Causal Intelligence Framework Welcome/i });
    expect(dialog).toHaveAttribute('data-reduced-motion', 'true');
    expect(screen.getByText(/Static intro active \(reduced motion\)/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Skip welcome animation/i })).toBeInTheDocument();
  });

  it('mounts cleanly via portal under StrictMode and restores body scroll lock on unmount', () => {
    vi.useFakeTimers();
    const onComplete = vi.fn();
    const { unmount } = render(
      <StrictMode>
        <WelcomeSplash onComplete={onComplete} durationMs={2600} />
      </StrictMode>
    );

    const dialog = screen.getByRole('dialog', { name: /Causal Intelligence Framework Welcome/i });
    expect(dialog.parentElement).toBe(document.body);
    expect(document.body.style.overflow).toBe('hidden');

    act(() => {
      vi.advanceTimersByTime(2600);
    });
    expect(dialog.className).toContain('exiting');

    // Pressing Escape during fade-out exits immediately and never double-calls onComplete
    fireEvent.keyDown(window, { key: 'Escape' });
    expect(onComplete).toHaveBeenCalledTimes(1);

    act(() => {
      vi.advanceTimersByTime(500);
    });
    expect(onComplete).toHaveBeenCalledTimes(1);

    unmount();
    expect(document.body.style.overflow).toBe('');
  });

  it('waits until the tab is visible before starting the auto-dismiss timer', () => {
    vi.useFakeTimers();
    const onComplete = vi.fn();
    let visibilityState: DocumentVisibilityState = 'hidden';
    const visibilitySpy = vi
      .spyOn(document, 'visibilityState', 'get')
      .mockImplementation(() => visibilityState);

    render(<WelcomeSplash onComplete={onComplete} durationMs={2600} />);

    act(() => {
      vi.advanceTimersByTime(5000);
    });
    // Still active because the tab was hidden
    expect(onComplete).not.toHaveBeenCalled();

    visibilityState = 'visible';
    act(() => {
      document.dispatchEvent(new Event('visibilitychange'));
    });

    act(() => {
      vi.advanceTimersByTime(2600 + 340);
    });
    expect(onComplete).toHaveBeenCalledTimes(1);
    visibilitySpy.mockRestore();
  });
});
