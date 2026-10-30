import { useEffect, useState, type RefObject } from "react";

/** Keep keyboard navigation inside an open reader/drawer, then return to its trigger. */
export function useFocusScope(active: boolean, container: RefObject<HTMLElement>) {
  useEffect(() => {
    if (!active || !container.current) return;
    const panel = container.current;
    const previous = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    const focusable = () => Array.from(panel.querySelectorAll<HTMLElement>(
      'button:not([disabled]), a[href], input:not([disabled]), textarea:not([disabled]), select:not([disabled]), [tabindex="0"]'
    )).filter((element) => element.getClientRects().length > 0 && getComputedStyle(element).visibility !== "hidden");
    const frame = requestAnimationFrame(() => (focusable()[0] ?? panel).focus());
    function trapTab(event: KeyboardEvent) {
      if (event.key !== "Tab") return;
      const items = focusable();
      const first = items[0] ?? panel;
      const last = items[items.length - 1] ?? panel;
      if (!panel.contains(document.activeElement) || (event.shiftKey && document.activeElement === first)) {
        event.preventDefault();
        (event.shiftKey ? last : first).focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    }
    document.addEventListener("keydown", trapTab);
    return () => {
      cancelAnimationFrame(frame);
      document.removeEventListener("keydown", trapTab);
      // App removes inert after effect cleanups; restore only once that update has run.
      requestAnimationFrame(() => {
        if (previous?.isConnected && previous.getClientRects().length && !previous.closest("[inert]")) previous.focus();
      });
    };
  }, [active, container]);
}

export function useMediaQuery(query: string) {
  const [matches, setMatches] = useState(() => window.matchMedia(query).matches);
  useEffect(() => {
    const media = window.matchMedia(query);
    const update = () => setMatches(media.matches);
    update();
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, [query]);
  return matches;
}
