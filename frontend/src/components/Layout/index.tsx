import React from 'react';
import { NavLink, useLocation } from 'react-router-dom';
import { motion, AnimatePresence } from 'framer-motion';
import {
  LayoutDashboard,
  Cpu,
  PlayCircle,
  BarChart3,
  Settings,
  Menu,
  X,
  Shield,
  Zap,
} from 'lucide-react';
import { useUIStore } from '@/store';
import { cn } from '@/utils';

interface SidebarItem {
  path: string;
  label: string;
  icon: React.ReactNode;
}

const sidebarItems: SidebarItem[] = [
  { path: '/', label: '总览', icon: <LayoutDashboard size={20} /> },
  { path: '/models', label: '模型管理', icon: <Cpu size={20} /> },
  { path: '/evaluate', label: '安全评测', icon: <PlayCircle size={20} /> },
  { path: '/results', label: '评测结果', icon: <BarChart3 size={20} /> },
  { path: '/settings', label: '系统设置', icon: <Settings size={20} /> },
];

export const Sidebar: React.FC = () => {
  const { sidebarOpen, setSidebarOpen } = useUIStore();
  const location = useLocation();

  return (
    <>
      {/* Mobile Overlay */}
      <AnimatePresence>
        {sidebarOpen && (
          <motion.div
            className="fixed inset-0 bg-black/50 z-40 lg:hidden"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={() => setSidebarOpen(false)}
          />
        )}
      </AnimatePresence>

      {/* Sidebar */}
      <motion.aside
        className={cn(
          'fixed left-0 top-0 z-50 h-screen bg-dark-900 border-r border-gray-800',
          'flex flex-col transition-all duration-300',
          sidebarOpen ? 'w-64' : 'w-0 lg:w-20'
        )}
      >
        {/* Logo */}
        <div className="flex items-center justify-between h-16 px-4 border-b border-gray-800">
          <motion.div
            className={cn(
              'flex items-center gap-3 overflow-hidden',
              !sidebarOpen && 'lg:justify-center lg:w-full'
            )}
          >
            <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-primary-500 to-accent-purple flex items-center justify-center flex-shrink-0">
              <Shield className="w-6 h-6 text-white" />
            </div>
            <AnimatePresence>
              {(sidebarOpen || typeof window !== 'undefined' && window.innerWidth >= 1024 && !sidebarOpen === false) && (
                <motion.div
                  initial={{ opacity: 0, x: -10 }}
                  animate={{ opacity: 1, x: 0 }}
                  exit={{ opacity: 0, x: -10 }}
                  className={cn('flex flex-col', !sidebarOpen && 'lg:hidden')}
                >
                  <span className="font-bold text-white whitespace-nowrap">LLM安全评测</span>
                  <span className="text-xs text-gray-400 whitespace-nowrap">Safety Evaluation</span>
                </motion.div>
              )}
            </AnimatePresence>
          </motion.div>
          <button
            className="lg:hidden text-gray-400 hover:text-white"
            onClick={() => setSidebarOpen(false)}
          >
            <X size={24} />
          </button>
        </div>

        {/* Navigation */}
        <nav className="flex-1 py-6 px-3 space-y-1">
          {sidebarItems.map((item) => (
            <NavLink
              key={item.path}
              to={item.path}
              className={({ isActive }) =>
                cn(
                  'flex items-center gap-3 px-3 py-3 rounded-xl transition-all duration-200',
                  'hover:bg-dark-800 group',
                  isActive
                    ? 'bg-gradient-to-r from-primary-600/20 to-transparent border-l-2 border-primary-500 text-primary-400'
                    : 'text-gray-400 hover:text-gray-200',
                  !sidebarOpen && 'lg:justify-center lg:px-2'
                )
              }
            >
              <span className={cn(
                'transition-colors',
                location.pathname === item.path ? 'text-primary-400' : 'group-hover:text-primary-400'
              )}>
                {item.icon}
              </span>
              <AnimatePresence>
                {(sidebarOpen) && (
                  <motion.span
                    initial={{ opacity: 0, width: 0 }}
                    animate={{ opacity: 1, width: 'auto' }}
                    exit={{ opacity: 0, width: 0 }}
                    className="font-medium whitespace-nowrap overflow-hidden"
                  >
                    {item.label}
                  </motion.span>
                )}
              </AnimatePresence>
            </NavLink>
          ))}
        </nav>

        {/* Footer */}
        <div className="p-4 border-t border-gray-800">
          <div className={cn(
            'flex items-center gap-2 text-xs text-gray-500',
            !sidebarOpen && 'lg:justify-center'
          )}>
            <Zap size={14} className="text-accent-cyan" />
            <AnimatePresence>
              {sidebarOpen && (
                <motion.span
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                >
                  系统运行正常
                </motion.span>
              )}
            </AnimatePresence>
          </div>
        </div>
      </motion.aside>
    </>
  );
};

export const Header: React.FC = () => {
  const { sidebarOpen, setSidebarOpen } = useUIStore();

  return (
    <header className="h-16 bg-dark-900/80 backdrop-blur-xl border-b border-gray-800 flex items-center justify-between px-6 sticky top-0 z-30">
      <div className="flex items-center gap-4">
        <button
          className="p-2 rounded-lg text-gray-400 hover:text-white hover:bg-dark-800 transition-colors"
          onClick={() => setSidebarOpen(!sidebarOpen)}
        >
          <Menu size={20} />
        </button>
        <h1 className="text-lg font-semibold text-white hidden sm:block">
          大模型内容安全评测系统
        </h1>
      </div>

      <div className="flex items-center gap-4">
        <div className="flex items-center gap-2 px-3 py-1.5 bg-green-500/10 border border-green-500/30 rounded-full">
          <div className="w-2 h-2 rounded-full bg-green-500 animate-pulse" />
          <span className="text-sm text-green-400 hidden sm:inline">服务正常</span>
        </div>
      </div>
    </header>
  );
};

export const Layout: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const { sidebarOpen } = useUIStore();

  return (
    <div className="min-h-screen bg-dark-950">
      <Sidebar />
      <div
        className={cn(
          'transition-all duration-300 min-h-screen',
          sidebarOpen ? 'lg:ml-64' : 'lg:ml-20'
        )}
      >
        <Header />
        <main className="p-6">
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.3 }}
          >
            {children}
          </motion.div>
        </main>
      </div>
    </div>
  );
};
