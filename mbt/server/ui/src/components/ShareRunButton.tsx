import { useCallback, useEffect, useId, useRef, useState } from "react";
import { Check, ChevronDown, Copy, FileText, Image as ImageIcon, Loader2, Share2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { api } from "@/lib/api";
import type { RunSummaryRecord } from "@/types/api";

export type ShareAction = "copy_image" | "open_image" | "open_pdf";

const STORAGE_KEY = "mbt-share-action";

interface ShareOption {
  id: ShareAction;
  label: string;
  description: string;
  icon: typeof Copy;
}

const SHARE_OPTIONS: ShareOption[] = [
  {
    id: "copy_image",
    label: "复制图片",
    description: "复制当前参数运行结果图到剪贴板",
    icon: Copy,
  },
  {
    id: "open_image",
    label: "下载图片",
    description: "下载当前参数运行结果图到本地",
    icon: ImageIcon,
  },
  {
    id: "open_pdf",
    label: "源码PDF",
    description: "下载附带策略源码的 PDF 到本地",
    icon: FileText,
  },
];

const ACTION_LABELS: Record<ShareAction, string> = {
  copy_image: "复制图片",
  open_image: "下载图片",
  open_pdf: "源码PDF",
};

function readSavedAction(): ShareAction {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw === "copy_image" || raw === "open_image" || raw === "open_pdf") {
      return raw;
    }
  } catch {
    // ignore storage errors
  }
  return "copy_image";
}

function saveAction(action: ShareAction) {
  try {
    localStorage.setItem(STORAGE_KEY, action);
  } catch {
    // ignore storage errors
  }
}

function triggerBrowserDownload(url: string) {
  const link = document.createElement("a");
  link.href = url;
  link.download = "";
  link.style.display = "none";
  document.body.append(link);
  link.click();
  link.remove();
}

async function fetchImageBlob(url: string): Promise<Blob> {
  const resp = await fetch(url);
  if (!resp.ok) {
    let detail = `${resp.status} ${resp.statusText}`;
    try {
      const body = await resp.json();
      if (body && typeof body.detail === "string") {
        detail = body.detail;
      }
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(detail);
  }
  return await resp.blob();
}

interface ShareRunButtonProps {
  run: RunSummaryRecord | null;
  onError?: (msg: string) => void;
}

export function ShareRunButton({ run, onError }: ShareRunButtonProps) {
  const menuId = useId();
  const anchorRef = useRef<HTMLDivElement | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const popoverRef = useRef<HTMLDivElement | null>(null);
  const menuGroupRef = useRef<HTMLDivElement | null>(null);
  const copyTimerRef = useRef<number | null>(null);
  const lastAnnounceRef = useRef("");
  const enterOnOpenRef = useRef(false);

  const [lastAction, setLastAction] = useState<ShareAction>(readSavedAction);
  const [menuOpen, setMenuOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [copied, setCopied] = useState(false);
  const [announcement, setAnnouncement] = useState("");

  const canShare = run?.status === "completed";
  const supportsPopover =
    typeof HTMLElement !== "undefined" &&
    Object.hasOwn(HTMLElement.prototype, "popover");

  const announce = useCallback((msg: string) => {
    const next = msg === lastAnnounceRef.current ? `${msg}\u00A0` : msg;
    lastAnnounceRef.current = msg;
    setAnnouncement(next);
  }, []);

  const syncFallbackPosition = useCallback(() => {
    const anchor = anchorRef.current;
    const pop = popoverRef.current;
    if (!anchor || !pop) return;
    if (typeof CSS !== "undefined" && CSS.supports("position-area: block-end")) return;

    const rect = anchor.getBoundingClientRect();
    const popWidth = Math.max(pop.offsetWidth || 240, 240);
    const popHeight = pop.offsetHeight || 168;
    const vw = window.innerWidth;
    const vh = window.innerHeight;

    let left = rect.right - popWidth;
    if (left < 8) left = Math.max(8, rect.left);
    if (left + popWidth > vw - 8) left = Math.max(8, vw - popWidth - 8);

    let top = rect.bottom + 4;
    if (top + popHeight > vh - 8 && rect.top - popHeight - 4 >= 8) {
      top = rect.top - popHeight - 4;
    }

    pop.style.setProperty("--share-popover-top", `${Math.round(top)}px`);
    pop.style.setProperty("--share-popover-left", `${Math.round(left)}px`);
  }, []);

  const closeMenu = useCallback(
    (restoreFocus: boolean) => {
      const pop = popoverRef.current;
      if (supportsPopover && pop) {
        try {
          if (pop.matches(":popover-open")) {
            (pop as HTMLElement & { hidePopover?: () => void }).hidePopover?.();
          }
        } catch {
          // ignore
        }
      }
      setMenuOpen(false);
      if (restoreFocus) {
        triggerRef.current?.focus({ preventScroll: true });
      }
    },
    [supportsPopover],
  );

  // Sync native popover toggle events & keyboard entry
  useEffect(() => {
    if (!supportsPopover) return;
    const pop = popoverRef.current;
    if (!pop) return;

    const onToggle = (e: Event) => {
      const te = e as Event & { newState?: string };
      const isOpen = te.newState === "open";
      setMenuOpen(isOpen);
      if (isOpen) {
        syncFallbackPosition();
        if (enterOnOpenRef.current) {
          enterOnOpenRef.current = false;
          const first = menuGroupRef.current?.querySelector<HTMLButtonElement>("button:not(:disabled)");
          first?.focus({ preventScroll: true });
        }
      } else {
        enterOnOpenRef.current = false;
      }
    };

    pop.addEventListener("toggle", onToggle);
    return () => pop.removeEventListener("toggle", onToggle);
  }, [supportsPopover, syncFallbackPosition]);

  // Fallback menu semantics when native focusgroup is unavailable
  useEffect(() => {
    const group = menuGroupRef.current;
    if (!group) return;
    if (typeof HTMLElement !== "undefined" && "focusGroup" in HTMLElement.prototype) {
      return;
    }
    group.setAttribute("role", "menu");
  }, []);

  // Fallback outside click / resize / Escape listeners
  useEffect(() => {
    if (!menuOpen) return;
    syncFallbackPosition();
    window.addEventListener("resize", syncFallbackPosition);
    if (supportsPopover) {
      return () => window.removeEventListener("resize", syncFallbackPosition);
    }

    const onPointerDown = (e: PointerEvent) => {
      if (!anchorRef.current?.contains(e.target as Node)) {
        closeMenu(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        closeMenu(true);
      }
    };
    window.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("resize", syncFallbackPosition);
      window.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [menuOpen, supportsPopover, syncFallbackPosition, closeMenu]);

  // Close menu if run becomes unshareable
  useEffect(() => {
    if (!canShare && menuOpen) {
      closeMenu(false);
    }
  }, [canShare, menuOpen, closeMenu]);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  const executeAction = useCallback(
    async (action: ShareAction) => {
      if (!run || run.status !== "completed") return;

      if (action === "open_image") {
        triggerBrowserDownload(api.shareImageUrl(run.id, true));
        announce("已开始下载运行结果图");
        return;
      }

      if (action === "open_pdf") {
        triggerBrowserDownload(api.sharePdfUrl(run.id, true));
        announce("已开始下载策略源码 PDF");
        return;
      }

      // copy_image
      if (!navigator.clipboard?.write || typeof ClipboardItem === "undefined") {
        const msg =
          "当前浏览器或非 HTTPS/localhost 环境不支持直接复制图片，请改用「下载图片」在新标签页右键复制。";
        onError?.(msg);
        announce("复制图片失败");
        return;
      }

      setBusy(true);
      try {
        const imgUrl = api.shareImageUrl(run.id);
        const blobPromise = fetchImageBlob(imgUrl);
        try {
          await navigator.clipboard.write([
            new ClipboardItem({ "image/png": blobPromise }),
          ]);
        } catch (err) {
          if (err instanceof TypeError) {
            const blob = await blobPromise;
            await navigator.clipboard.write([
              new ClipboardItem({ "image/png": blob }),
            ]);
          } else {
            throw err;
          }
        }

        if (copyTimerRef.current !== null) {
          window.clearTimeout(copyTimerRef.current);
        }
        setCopied(true);
        announce("已复制结果图到剪贴板");
        copyTimerRef.current = window.setTimeout(() => {
          setCopied(false);
          copyTimerRef.current = null;
        }, 2000);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        onError?.(`复制图片失败：${msg}`);
        announce("复制图片失败");
      } finally {
        setBusy(false);
      }
    },
    [run, onError, announce],
  );

  function handleSelectOption(action: ShareAction) {
    setLastAction(action);
    saveAction(action);
    closeMenu(false);
    void executeAction(action);
  }

  function handleTriggerClick() {
    if (!canShare) return;
    if (!supportsPopover) {
      setMenuOpen((prev) => {
        const next = !prev;
        if (next) {
          window.requestAnimationFrame(() => syncFallbackPosition());
        }
        return next;
      });
    }
  }

  function handleTriggerKeyDown(e: React.KeyboardEvent<HTMLButtonElement>) {
    if (!canShare) return;
    if (e.key === "ArrowDown") {
      e.preventDefault();
      if (menuOpen) {
        const first = menuGroupRef.current?.querySelector<HTMLButtonElement>("button:not(:disabled)");
        first?.focus({ preventScroll: true });
        return;
      }
      enterOnOpenRef.current = true;
      if (supportsPopover) {
        triggerRef.current?.click();
      } else {
        setMenuOpen(true);
        window.requestAnimationFrame(() => {
          syncFallbackPosition();
          const first = menuGroupRef.current?.querySelector<HTMLButtonElement>("button:not(:disabled)");
          first?.focus({ preventScroll: true });
        });
      }
    } else if (e.key === "Enter" || e.key === " ") {
      enterOnOpenRef.current = true;
    }
  }

  function handleMenuKeyDown(e: React.KeyboardEvent<HTMLDivElement>) {
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      closeMenu(true);
      return;
    }
    if (e.key === "Tab") {
      closeMenu(false);
      return;
    }
    if ("focusGroup" in HTMLElement.prototype) return;

    if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(e.key)) return;
    const group = menuGroupRef.current;
    if (!group) return;
    const items = Array.from(group.querySelectorAll<HTMLButtonElement>("button:not(:disabled)"));
    if (items.length === 0) return;

    e.preventDefault();
    const curIdx = items.indexOf(document.activeElement as HTMLButtonElement);
    let nextIdx = 0;
    if (e.key === "Home") {
      nextIdx = 0;
    } else if (e.key === "End") {
      nextIdx = items.length - 1;
    } else if (e.key === "ArrowDown") {
      nextIdx = curIdx < 0 ? 0 : (curIdx + 1) % items.length;
    } else if (e.key === "ArrowUp") {
      nextIdx = curIdx < 0 ? items.length - 1 : (curIdx - 1 + items.length) % items.length;
    }
    items[nextIdx].focus({ preventScroll: true });
  }

  const mainTitle = canShare
    ? `分享（点击直接执行：${ACTION_LABELS[lastAction]}）`
    : "请先运行当前参数并等待完成后再分享";

  return (
    <div ref={anchorRef} className="mbt-share-anchor relative inline-flex items-stretch">
      <Button
        type="button"
        variant="outline"
        size="sm"
        className="rounded-r-none border-r-0"
        disabled={!canShare || busy}
        title={mainTitle}
        onClick={() => void executeAction(lastAction)}
      >
        {busy ? (
          <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
        ) : copied ? (
          <Check className="h-3.5 w-3.5 text-emerald-500" aria-hidden="true" />
        ) : (
          <Share2 className="h-3.5 w-3.5" aria-hidden="true" />
        )}
        <span>{copied ? "已复制" : "分享"}</span>
      </Button>

      <Button
        ref={triggerRef}
        type="button"
        variant="outline"
        size="sm"
        className="rounded-l-none px-1.5"
        disabled={!canShare}
        title="选择分享方式"
        aria-label="选择分享方式"
        aria-haspopup="menu"
        aria-expanded={menuOpen}
        aria-controls={menuId}
        {...(supportsPopover ? { popoverTarget: menuId } : {})}
        onClick={handleTriggerClick}
        onKeyDown={handleTriggerKeyDown}
      >
        <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
      </Button>

      <div
        ref={popoverRef}
        id={menuId}
        popover={supportsPopover ? "auto" : undefined}
        data-open={menuOpen ? "true" : "false"}
        hidden={!supportsPopover && !menuOpen}
        className="mbt-share-popover z-50 min-w-[244px] rounded-md border bg-popover p-1 text-popover-foreground shadow-lg"
      >
        <div
          ref={menuGroupRef}
          {...({ focusgroup: "menu nomemory" } as Record<string, string>)}
          aria-label="分享操作"
          onKeyDown={handleMenuKeyDown}
          className="flex flex-col gap-0.5"
        >
          {SHARE_OPTIONS.map((opt) => {
            const Icon = opt.icon;
            const selected = lastAction === opt.id;
            return (
              <button
                key={opt.id}
                type="button"
                role="menuitemradio"
                aria-checked={selected}
                onClick={() => handleSelectOption(opt.id)}
                className="flex w-full items-start gap-2 rounded-sm px-2.5 py-2 text-left text-xs transition-colors hover:bg-accent hover:text-accent-foreground focus-visible:bg-accent focus-visible:text-accent-foreground focus-visible:outline-none cursor-pointer"
              >
                <span className="mt-0.5 flex h-4 w-4 shrink-0 items-center justify-center text-primary">
                  {selected ? <Check className="h-3.5 w-3.5" aria-hidden="true" /> : null}
                </span>
                <Icon className="mt-0.5 h-3.5 w-3.5 shrink-0 text-muted-foreground" aria-hidden="true" />
                <span className="min-w-0 flex-1">
                  <span className="block font-medium text-foreground">{opt.label}</span>
                  <span className="block text-[11px] text-muted-foreground">{opt.description}</span>
                </span>
              </button>
            );
          })}
        </div>
      </div>

      <span role="status" className="sr-only">
        {announcement}
      </span>
    </div>
  );
}
