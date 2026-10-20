"use client";
import { useState } from "react";
import { PanelLeft, Settings, SquarePen } from "lucide-react";
import { RecognizerProvider, useRecognizer } from "@/lib/app/recognizer";
import { SettingsProvider, useSettings } from "@/lib/app/settings";
import { ChatView } from "./chat/chat-view";
import type { ChatMessage } from "./chat/messages";
import { SettingsDialog } from "./shell/settings-dialog";
import { Sidebar, type View } from "./shell/sidebar";
import { TeachView } from "./teach/teach-view";
import { IconButton, Segmented } from "./ui";

export function App() {
  return (
    <SettingsProvider>
      <RecognizerProvider>
        <Shell />
      </RecognizerProvider>
    </SettingsProvider>
  );
}

function Shell() {
  const { settings, update } = useSettings();
  const { taughtSignCount } = useRecognizer();
  const [view, setView] = useState<View>("chat");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [chatKey, setChatKey] = useState(0);
  const [desktopOpen, setDesktopOpen] = useState(true);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);

  const go = (v: View) => {
    setView(v);
    setMobileOpen(false);
  };
  const newChat = () => {
    setMessages([]);
    setChatKey((k) => k + 1); // also closes the camera and resets player state
    go("chat");
  };

  const sidebar = (
    <Sidebar
      view={view}
      onView={go}
      onNew={newChat}
      onSettings={() => {
        setMobileOpen(false);
        setSettingsOpen(true);
      }}
      onCollapse={() => {
        setDesktopOpen(false);
        setMobileOpen(false);
      }}
      taughtCount={taughtSignCount}
    />
  );

  return (
    <div className="flex h-full">
      {/* Desktop: inline, collapsible. */}
      {desktopOpen && <div className="hidden h-full shrink-0 md:block">{sidebar}</div>}
      {/* Mobile: overlay drawer. */}
      {mobileOpen && (
        <div className="fixed inset-0 z-40 md:hidden">
          <button type="button" aria-label="Close menu" className="absolute inset-0 bg-black/50" onClick={() => setMobileOpen(false)} />
          <div className="relative h-full w-fit shadow-2xl">{sidebar}</div>
        </div>
      )}

      <div className="flex h-full min-w-0 flex-1 flex-col">
        <header className="grid h-14 shrink-0 grid-cols-[1fr_auto_1fr] items-center px-2">
          <div className="flex items-center gap-1">
            <IconButton label="Open sidebar" className="md:hidden" onClick={() => setMobileOpen(true)}>
              <PanelLeft className="size-5" />
            </IconButton>
            {!desktopOpen && (
              <>
                <IconButton label="Open sidebar" className="hidden md:grid" onClick={() => setDesktopOpen(true)}>
                  <PanelLeft className="size-5" />
                </IconButton>
                <IconButton label="New conversation" className="hidden md:grid" onClick={newChat}>
                  <SquarePen className="size-5" />
                </IconButton>
              </>
            )}
          </div>
          <Segmented
            label="Language"
            value={settings.lang}
            onChange={(lang) => update({ lang })}
            options={[
              { value: "en", label: "English" },
              { value: "hi", label: "हिंदी" },
            ]}
          />
          <div className="flex justify-end">
            <IconButton label="Settings" className={desktopOpen ? "md:hidden" : ""} onClick={() => setSettingsOpen(true)}>
              <Settings className="size-5" />
            </IconButton>
          </div>
        </header>

        <main className="min-h-0 flex-1">{view === "chat" ? <ChatView key={chatKey} messages={messages} setMessages={setMessages} onTeach={() => go("teach")} /> : <TeachView />}</main>
      </div>

      <SettingsDialog open={settingsOpen} onClose={() => setSettingsOpen(false)} />
    </div>
  );
}
