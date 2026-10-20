"use client";
import { GraduationCap, MessageSquare, PanelLeft, Settings, SquarePen } from "lucide-react";
import type { ReactNode } from "react";
import { IconButton } from "../ui";

export type View = "chat" | "teach";

function Item({ icon, label, active, onClick }: { icon: ReactNode; label: string; active?: boolean; onClick: () => void }) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-current={active ? "page" : undefined}
      className={`flex w-full cursor-pointer items-center gap-3 rounded-xl px-3 py-2 text-left text-sm transition hover:bg-hover ${active ? "bg-hover" : ""}`}
    >
      <span className="text-muted">{icon}</span>
      {label}
    </button>
  );
}

export function Sidebar({ view, onView, onNew, onSettings, onCollapse, taughtCount }: { view: View; onView: (v: View) => void; onNew: () => void; onSettings: () => void; onCollapse: () => void; taughtCount: number }) {
  return (
    <nav aria-label="Main" className="flex h-full w-[260px] flex-col bg-sidebar px-2 pt-2 pb-3">
      <div className="flex items-center justify-between px-2 pb-3">
        <span className="text-lg font-semibold tracking-tight">
          Mudra<span className="text-brand">AI</span>
        </span>
        <IconButton label="Close sidebar" onClick={onCollapse}>
          <PanelLeft className="size-5" />
        </IconButton>
      </div>
      <Item icon={<SquarePen className="size-4.5" />} label="New conversation" onClick={onNew} />
      <Item icon={<MessageSquare className="size-4.5" />} label="Conversation" active={view === "chat"} onClick={() => onView("chat")} />
      <Item icon={<GraduationCap className="size-4.5" />} label={taughtCount ? `Teach signs · ${taughtCount}` : "Teach signs"} active={view === "teach"} onClick={() => onView("teach")} />

      <p className="mt-6 px-3 text-xs leading-relaxed text-faint">Conversations are not saved. Camera video never leaves this device.</p>

      <div className="mt-auto">
        <Item icon={<Settings className="size-4.5" />} label="Settings" onClick={onSettings} />
      </div>
    </nav>
  );
}
