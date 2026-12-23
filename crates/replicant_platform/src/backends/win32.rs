use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::num::NonZeroIsize;
use std::ptr::{null, null_mut};
use std::sync::Once;

use raw_window_handle::{
    RawDisplayHandle, RawWindowHandle, Win32WindowHandle, WindowsDisplayHandle,
};

use crate::PlatformBackendKind;
use crate::backends::win32_hid::HidGamepadManager;
use crate::backends::win32_xinput::XInputManager;
use crate::error::{PlatformError, PlatformResult};
use crate::event::{InputEvent, PlatformEvents, PumpStatus, WindowEvent};
use crate::input::{KeyCode, MouseButton};
use crate::window::{CursorMode, PhysicalExtent, SurfaceTarget, WindowDesc, WindowId, WindowMode};

type Hwnd = *mut c_void;
type Hinstance = *mut c_void;
type Hicon = *mut c_void;
type Hcursor = *mut c_void;
type Hbrush = *mut c_void;
type Hmenu = *mut c_void;
type Hrawinput = *mut c_void;
type Wparam = usize;
type Lparam = isize;
type Lresult = isize;
type Bool = i32;
type Uint = u32;
type Dword = u32;
type Atom = u16;

type WndProc = unsafe extern "system" fn(Hwnd, Uint, Wparam, Lparam) -> Lresult;

#[repr(C)]
struct WndClassExW {
    cb_size: Uint,
    style: Uint,
    lpfn_wnd_proc: Option<WndProc>,
    cb_cls_extra: i32,
    cb_wnd_extra: i32,
    h_instance: Hinstance,
    h_icon: Hicon,
    h_cursor: Hcursor,
    hbr_background: Hbrush,
    lpsz_menu_name: *const u16,
    lpsz_class_name: *const u16,
    h_icon_sm: Hicon,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Point {
    x: i32,
    y: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

#[repr(C)]
struct Msg {
    hwnd: Hwnd,
    message: Uint,
    w_param: Wparam,
    l_param: Lparam,
    time: Dword,
    pt: Point,
}

#[repr(C)]
struct RawInputDevice {
    us_usage_page: u16,
    us_usage: u16,
    dw_flags: Dword,
    hwnd_target: Hwnd,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RawInputHeader {
    dw_type: Dword,
    dw_size: Dword,
    h_device: *mut c_void,
    w_param: Wparam,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RawMouse {
    us_flags: u16,
    _union_align_pad: u16,
    ul_buttons: u32,
    ul_raw_buttons: u32,
    l_last_x: i32,
    l_last_y: i32,
    ul_extra_information: u32,
}

const _: () = assert!(std::mem::size_of::<RawMouse>() == 24);

#[repr(C)]
#[derive(Clone, Copy)]
struct RawInputMousePacket {
    header: RawInputHeader,
    mouse: RawMouse,
}

windows_link::link!("kernel32.dll" "system" fn GetModuleHandleW(lpmodulename: *const u16) -> Hinstance);
windows_link::link!("kernel32.dll" "system" fn GetLastError() -> Dword);

windows_link::link!("user32.dll" "system" fn SetProcessDpiAwarenessContext(value: isize) -> Bool);
windows_link::link!("user32.dll" "system" fn RegisterClassExW(lpwcx: *const WndClassExW) -> Atom);
windows_link::link!("user32.dll" "system" fn LoadCursorW(hinstance: Hinstance, lpcursorname: *const u16) -> Hcursor);
windows_link::link!("user32.dll" "system" fn CreateWindowExW(
    dwexstyle: Dword,
    lpclassname: *const u16,
    lpwindowname: *const u16,
    dwstyle: Dword,
    x: i32,
    y: i32,
    nwidth: i32,
    nheight: i32,
    hwndparent: Hwnd,
    hmenu: Hmenu,
    hinstance: Hinstance,
    lpparam: *const c_void
) -> Hwnd);
windows_link::link!("user32.dll" "system" fn DestroyWindow(hwnd: Hwnd) -> Bool);
windows_link::link!("user32.dll" "system" fn ShowWindow(hwnd: Hwnd, ncmdshow: i32) -> Bool);
windows_link::link!("user32.dll" "system" fn SetWindowTextW(hwnd: Hwnd, lpstring: *const u16) -> Bool);
windows_link::link!("user32.dll" "system" fn DefWindowProcW(hwnd: Hwnd, msg: Uint, wparam: Wparam, lparam: Lparam) -> Lresult);
windows_link::link!("user32.dll" "system" fn PeekMessageW(lpmsg: *mut Msg, hwnd: Hwnd, wmsgfiltermin: Uint, wmsgfiltermax: Uint, wremovemsg: Uint) -> Bool);
windows_link::link!("user32.dll" "system" fn TranslateMessage(lpmsg: *const Msg) -> Bool);
windows_link::link!("user32.dll" "system" fn DispatchMessageW(lpmsg: *const Msg) -> Lresult);
windows_link::link!("user32.dll" "system" fn GetClientRect(hwnd: Hwnd, lprect: *mut Rect) -> Bool);
windows_link::link!("user32.dll" "system" fn AdjustWindowRectExForDpi(lprect: *mut Rect, dwstyle: Dword, bmenu: Bool, dwexstyle: Dword, dpi: Uint) -> Bool);
windows_link::link!("user32.dll" "system" fn GetDpiForSystem() -> Uint);
windows_link::link!("user32.dll" "system" fn GetDpiForWindow(hwnd: Hwnd) -> Uint);
windows_link::link!("user32.dll" "system" fn SetWindowPos(hwnd: Hwnd, hwndinsertafter: Hwnd, x: i32, y: i32, cx: i32, cy: i32, uflags: Uint) -> Bool);
windows_link::link!("user32.dll" "system" fn ValidateRect(hwnd: Hwnd, lprect: *const Rect) -> Bool);
windows_link::link!("user32.dll" "system" fn RegisterRawInputDevices(prawinputdevices: *const RawInputDevice, uinumdevices: Uint, cbsize: Uint) -> Bool);
windows_link::link!("user32.dll" "system" fn GetRawInputData(hrawinput: Hrawinput, uicommand: Uint, pdata: *mut c_void, pcbsize: *mut Uint, cbsizeheader: Uint) -> Uint);
windows_link::link!("user32.dll" "system" fn ShowCursor(bshow: Bool) -> i32);
windows_link::link!("user32.dll" "system" fn ClipCursor(lprect: *const Rect) -> Bool);
windows_link::link!("user32.dll" "system" fn ClientToScreen(hwnd: Hwnd, lppoint: *mut Point) -> Bool);
windows_link::link!("user32.dll" "system" fn SetCapture(hwnd: Hwnd) -> Hwnd);
windows_link::link!("user32.dll" "system" fn ReleaseCapture() -> Bool);
windows_link::link!("user32.dll" "system" fn GetSystemMetrics(nindex: i32) -> i32);

const CS_HREDRAW: Uint = 0x0002;
const CS_VREDRAW: Uint = 0x0001;
const IDC_ARROW_ID: usize = 32512;

const WS_OVERLAPPED: Dword = 0x0000_0000;
const WS_POPUP: Dword = 0x8000_0000;
const WS_CAPTION: Dword = 0x00C0_0000;
const WS_SYSMENU: Dword = 0x0008_0000;
const WS_THICKFRAME: Dword = 0x0004_0000;
const WS_MINIMIZEBOX: Dword = 0x0002_0000;
const WS_MAXIMIZEBOX: Dword = 0x0001_0000;
const WS_OVERLAPPEDWINDOW: Dword =
    WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_THICKFRAME | WS_MINIMIZEBOX | WS_MAXIMIZEBOX;
const WS_EX_APPWINDOW: Dword = 0x0004_0000;

const CW_USEDEFAULT: i32 = i32::MIN;
const SW_SHOW: i32 = 5;
const PM_REMOVE: Uint = 0x0001;

const SWP_NOZORDER: Uint = 0x0004;
const SWP_NOACTIVATE: Uint = 0x0010;

const SM_CXSCREEN: i32 = 0;
const SM_CYSCREEN: i32 = 1;

// DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = ((DPI_AWARENESS_CONTEXT)-4)
const DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2: isize = -4;

const WM_DESTROY: Uint = 0x0002;
const WM_SIZE: Uint = 0x0005;
const WM_SETFOCUS: Uint = 0x0007;
const WM_KILLFOCUS: Uint = 0x0008;
const WM_PAINT: Uint = 0x000F;
const WM_CLOSE: Uint = 0x0010;
const WM_QUIT: Uint = 0x0012;
const WM_INPUT_DEVICE_CHANGE: Uint = 0x00FE;
const WM_INPUT: Uint = 0x00FF;
const WM_KEYDOWN: Uint = 0x0100;
const WM_KEYUP: Uint = 0x0101;
const WM_CHAR: Uint = 0x0102;
const WM_SYSKEYDOWN: Uint = 0x0104;
const WM_SYSKEYUP: Uint = 0x0105;
const WM_MOUSEMOVE: Uint = 0x0200;
const WM_LBUTTONDOWN: Uint = 0x0201;
const WM_LBUTTONUP: Uint = 0x0202;
const WM_RBUTTONDOWN: Uint = 0x0204;
const WM_RBUTTONUP: Uint = 0x0205;
const WM_MBUTTONDOWN: Uint = 0x0207;
const WM_MBUTTONUP: Uint = 0x0208;
const WM_MOUSEWHEEL: Uint = 0x020A;
const WM_XBUTTONDOWN: Uint = 0x020B;
const WM_XBUTTONUP: Uint = 0x020C;
const WM_MOUSEHWHEEL: Uint = 0x020E;
const WM_DEVICECHANGE: Uint = 0x0219;
const WM_DPICHANGED: Uint = 0x02E0;

const VK_F4: Wparam = 0x73;
const DBT_DEVNODES_CHANGED: Wparam = 0x0007;
const GIDC_ARRIVAL: Wparam = 1;
const GIDC_REMOVAL: Wparam = 2;

const HID_USAGE_PAGE_GENERIC: u16 = 0x01;
const HID_USAGE_GENERIC_MOUSE: u16 = 0x02;
const HID_USAGE_GENERIC_JOYSTICK: u16 = 0x04;
const HID_USAGE_GENERIC_GAMEPAD: u16 = 0x05;
const RIDEV_DEVNOTIFY: Dword = 0x0000_2000;
const RID_INPUT: Uint = 0x1000_0003;
const RIM_TYPEMOUSE: Dword = 0;
const RIM_TYPEHID: Dword = 2;
const MOUSE_MOVE_ABSOLUTE: u16 = 0x01;

#[derive(Clone, Copy)]
struct HwndRouteEntry {
    window_id: WindowId,
    scale_factor: f64,
    physical_extent: PhysicalExtent,
}

struct ThreadPumpQueues {
    hwnd_routes: HashMap<isize, HwndRouteEntry>,
    window_events: Vec<WindowEvent>,
    input_events: Vec<InputEvent>,
    hid_gamepads: HidGamepadManager,
    raw_input_scratch: Vec<u8>,
    gamepad_rescan_requested: bool,
    focus_changed: Option<bool>,
}

impl Default for ThreadPumpQueues {
    fn default() -> Self {
        Self {
            hwnd_routes: HashMap::new(),
            window_events: Vec::new(),
            input_events: Vec::new(),
            hid_gamepads: HidGamepadManager::new(),
            raw_input_scratch: Vec::with_capacity(128),
            gamepad_rescan_requested: false,
            focus_changed: None,
        }
    }
}

thread_local! {
    static WIN32_PUMP_STATE: RefCell<ThreadPumpQueues> = RefCell::new(ThreadPumpQueues::default());
}

static REGISTER_CLASS_ONCE: Once = Once::new();
const WINDOW_CLASS_NAME: &str = "ReplicantEngineWin32Window";

fn to_wide_null(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

fn ensure_window_class_registered(hinstance: Hinstance) -> PlatformResult<()> {
    let mut reg_error: Option<PlatformError> = None;

    REGISTER_CLASS_ONCE.call_once(|| {
        // Opt into Per-Monitor V2 DPI scaling before any HWND is created.
        unsafe {
            let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        }

        let class_name = to_wide_null(WINDOW_CLASS_NAME);
        let cursor = unsafe { LoadCursorW(null_mut(), IDC_ARROW_ID as *const u16) };

        let wc = WndClassExW {
            cb_size: std::mem::size_of::<WndClassExW>() as Uint,
            style: CS_HREDRAW | CS_VREDRAW,
            lpfn_wnd_proc: Some(replicant_wnd_proc),
            cb_cls_extra: 0,
            cb_wnd_extra: 0,
            h_instance: hinstance,
            h_icon: null_mut(),
            h_cursor: cursor,
            hbr_background: null_mut(),
            lpsz_menu_name: null(),
            lpsz_class_name: class_name.as_ptr(),
            h_icon_sm: null_mut(),
        };

        let atom = unsafe { RegisterClassExW(&wc) };
        if atom == 0 {
            let code = unsafe { GetLastError() } as i32;
            reg_error = Some(PlatformError::OsError {
                backend: PlatformBackendKind::Win32,
                code,
                message: "RegisterClassExW failed".to_string(),
            });
            return;
        }

        // Register HID raw mouse input for unaccelerated camera deltas (`WM_INPUT`).
        let raw_mouse = RawInputDevice {
            us_usage_page: HID_USAGE_PAGE_GENERIC,
            us_usage: HID_USAGE_GENERIC_MOUSE,
            dw_flags: 0,
            hwnd_target: null_mut(),
        };
        unsafe {
            let _ = RegisterRawInputDevices(
                &raw_mouse,
                1,
                std::mem::size_of::<RawInputDevice>() as Uint,
            );
        }
    });

    if let Some(err) = reg_error {
        Err(err)
    } else {
        Ok(())
    }
}

struct Win32WindowSlot {
    generation: u32,
    hwnd: Option<Hwnd>,
    title: String,
    cursor_mode: CursorMode,
}

pub struct Win32Platform {
    hinstance: Hinstance,
    windows: Vec<Win32WindowSlot>,
    free_slots: Vec<u32>,
    exit_requested: Option<i32>,
    xinput: XInputManager,
    hid_registered_hwnd: Option<Hwnd>,
}

fn register_raw_hid_gamepads(hwnd: Hwnd) {
    let devices = [
        RawInputDevice {
            us_usage_page: HID_USAGE_PAGE_GENERIC,
            us_usage: HID_USAGE_GENERIC_GAMEPAD,
            dw_flags: RIDEV_DEVNOTIFY,
            hwnd_target: hwnd,
        },
        RawInputDevice {
            us_usage_page: HID_USAGE_PAGE_GENERIC,
            us_usage: HID_USAGE_GENERIC_JOYSTICK,
            dw_flags: RIDEV_DEVNOTIFY,
            hwnd_target: hwnd,
        },
    ];
    unsafe {
        let _ = RegisterRawInputDevices(
            devices.as_ptr(),
            devices.len() as Uint,
            std::mem::size_of::<RawInputDevice>() as Uint,
        );
    }
}

impl Win32Platform {
    pub fn new() -> PlatformResult<Self> {
        let hinstance = unsafe { GetModuleHandleW(null()) };
        ensure_window_class_registered(hinstance)?;
        Ok(Self {
            hinstance,
            windows: Vec::new(),
            free_slots: Vec::new(),
            exit_requested: None,
            xinput: XInputManager::new(),
            hid_registered_hwnd: None,
        })
    }

    pub fn create_window(&mut self, desc: &WindowDesc) -> PlatformResult<WindowId> {
        let system_dpi = unsafe {
            let dpi = GetDpiForSystem();
            if dpi == 0 { 96 } else { dpi }
        };
        let initial_scale = (system_dpi as f64) / 96.0;
        let desired_physical = desc.logical_size.to_physical(initial_scale);

        let (style, ex_style, x, y, width, height) = match desc.mode {
            WindowMode::BorderlessFullscreen | WindowMode::ExclusiveFullscreen => {
                let screen_w = unsafe { GetSystemMetrics(SM_CXSCREEN) }.max(1);
                let screen_h = unsafe { GetSystemMetrics(SM_CYSCREEN) }.max(1);
                (WS_POPUP, WS_EX_APPWINDOW, 0, 0, screen_w, screen_h)
            }
            WindowMode::Windowed => {
                let mut st = if desc.decorated {
                    WS_OVERLAPPEDWINDOW
                } else {
                    WS_POPUP
                };
                if !desc.resizable && desc.decorated {
                    st &= !(WS_THICKFRAME | WS_MAXIMIZEBOX);
                }
                let mut rect = Rect {
                    left: 0,
                    top: 0,
                    right: desired_physical.width.max(1) as i32,
                    bottom: desired_physical.height.max(1) as i32,
                };
                unsafe {
                    let _ = AdjustWindowRectExForDpi(&mut rect, st, 0, WS_EX_APPWINDOW, system_dpi);
                }
                (
                    st,
                    WS_EX_APPWINDOW,
                    CW_USEDEFAULT,
                    CW_USEDEFAULT,
                    (rect.right - rect.left).max(1),
                    (rect.bottom - rect.top).max(1),
                )
            }
        };

        let class_name = to_wide_null(WINDOW_CLASS_NAME);
        let title_wide = to_wide_null(&desc.title);

        let hwnd = unsafe {
            CreateWindowExW(
                ex_style,
                class_name.as_ptr(),
                title_wide.as_ptr(),
                style,
                x,
                y,
                width,
                height,
                null_mut(),
                null_mut(),
                self.hinstance,
                null(),
            )
        };

        if hwnd.is_null() {
            let code = unsafe { GetLastError() } as i32;
            return Err(PlatformError::OsError {
                backend: PlatformBackendKind::Win32,
                code,
                message: "CreateWindowExW returned NULL".to_string(),
            });
        }

        let window_id = self.insert_hwnd(hwnd, desc.title.clone());
        let actual_dpi = unsafe {
            let dpi = GetDpiForWindow(hwnd);
            if dpi == 0 { system_dpi } else { dpi }
        };
        let scale_factor = (actual_dpi as f64) / 96.0;
        let physical_extent = query_client_extent(hwnd);

        WIN32_PUMP_STATE.with(|state| {
            let mut s = state.borrow_mut();
            s.hwnd_routes.insert(
                hwnd as isize,
                HwndRouteEntry {
                    window_id,
                    scale_factor,
                    physical_extent,
                },
            );
            s.window_events.push(WindowEvent::Created {
                window: window_id,
                physical_extent,
                scale_factor,
            });
        });

        if self.hid_registered_hwnd.is_none() {
            register_raw_hid_gamepads(hwnd);
            self.hid_registered_hwnd = Some(hwnd);
        }

        if desc.visible {
            unsafe {
                let _ = ShowWindow(hwnd, SW_SHOW);
            }
        }

        Ok(window_id)
    }

    fn insert_hwnd(&mut self, hwnd: Hwnd, title: String) -> WindowId {
        if let Some(index) = self.free_slots.pop() {
            let slot = &mut self.windows[index as usize];
            slot.hwnd = Some(hwnd);
            slot.title = title;
            slot.cursor_mode = CursorMode::Normal;
            WindowId::new(index, slot.generation)
        } else {
            let index = self.windows.len() as u32;
            let generation = 1;
            self.windows.push(Win32WindowSlot {
                generation,
                hwnd: Some(hwnd),
                title,
                cursor_mode: CursorMode::Normal,
            });
            WindowId::new(index, generation)
        }
    }

    fn lookup_hwnd(&self, id: WindowId) -> PlatformResult<Hwnd> {
        let slot = self
            .windows
            .get(id.index() as usize)
            .ok_or(PlatformError::InvalidWindowId)?;
        if slot.generation != id.generation() {
            return Err(PlatformError::InvalidWindowId);
        }
        slot.hwnd.ok_or(PlatformError::WindowAlreadyClosed)
    }

    pub fn destroy_window(&mut self, id: WindowId) -> PlatformResult<()> {
        let slot = self
            .windows
            .get_mut(id.index() as usize)
            .ok_or(PlatformError::InvalidWindowId)?;
        if slot.generation != id.generation() {
            return Err(PlatformError::InvalidWindowId);
        }
        let hwnd = slot.hwnd.take().ok_or(PlatformError::WindowAlreadyClosed)?;
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.free_slots.push(id.index());

        unsafe {
            let _ = DestroyWindow(hwnd);
        }
        WIN32_PUMP_STATE.with(|state| {
            state.borrow_mut().hwnd_routes.remove(&(hwnd as isize));
        });
        if self.hid_registered_hwnd == Some(hwnd) {
            self.hid_registered_hwnd = self.windows.iter().find_map(|s| s.hwnd);
            if let Some(next_hwnd) = self.hid_registered_hwnd {
                register_raw_hid_gamepads(next_hwnd);
            }
        }
        Ok(())
    }

    pub fn active_window_count(&self) -> usize {
        self.windows.iter().filter(|s| s.hwnd.is_some()).count()
    }

    pub fn set_window_title(&mut self, id: WindowId, title: &str) -> PlatformResult<()> {
        let hwnd = self.lookup_hwnd(id)?;
        let wide = to_wide_null(title);
        unsafe {
            let _ = SetWindowTextW(hwnd, wide.as_ptr());
        }
        self.windows[id.index() as usize].title = title.to_string();
        Ok(())
    }

    pub fn set_cursor_mode(&mut self, id: WindowId, mode: CursorMode) -> PlatformResult<()> {
        let hwnd = self.lookup_hwnd(id)?;
        let prev = self.windows[id.index() as usize].cursor_mode;
        if prev == mode {
            return Ok(());
        }

        unsafe {
            match (prev, mode) {
                (CursorMode::LockedHidden, _) => {
                    let _ = ShowCursor(1);
                }
                (_, CursorMode::LockedHidden) => {
                    let _ = ShowCursor(0);
                }
                _ => {}
            }

            match mode {
                CursorMode::Normal => {
                    let _ = ClipCursor(null());
                }
                CursorMode::Confined | CursorMode::LockedHidden => {
                    let mut client = Rect::default();
                    if GetClientRect(hwnd, &mut client) != 0 {
                        let mut top_left = Point {
                            x: client.left,
                            y: client.top,
                        };
                        let mut bottom_right = Point {
                            x: client.right,
                            y: client.bottom,
                        };
                        let _ = ClientToScreen(hwnd, &mut top_left);
                        let _ = ClientToScreen(hwnd, &mut bottom_right);
                        let clip = Rect {
                            left: top_left.x,
                            top: top_left.y,
                            right: bottom_right.x,
                            bottom: bottom_right.y,
                        };
                        let _ = ClipCursor(&clip);
                    }
                }
            }
        }

        self.windows[id.index() as usize].cursor_mode = mode;
        Ok(())
    }

    pub fn window_extent(&self, id: WindowId) -> PlatformResult<PhysicalExtent> {
        let hwnd = self.lookup_hwnd(id)?;
        Ok(query_client_extent(hwnd))
    }

    pub fn window_scale_factor(&self, id: WindowId) -> PlatformResult<f64> {
        let hwnd = self.lookup_hwnd(id)?;
        let dpi = unsafe {
            let d = GetDpiForWindow(hwnd);
            if d == 0 { 96 } else { d }
        };
        Ok((dpi as f64) / 96.0)
    }

    pub fn surface_target(&self, id: WindowId) -> PlatformResult<SurfaceTarget<'_>> {
        let hwnd = self.lookup_hwnd(id)?;
        let hwnd_nz = NonZeroIsize::new(hwnd as isize).ok_or(PlatformError::InvalidWindowId)?;
        let mut win32_handle = Win32WindowHandle::new(hwnd_nz);
        if let Some(hinst_nz) = NonZeroIsize::new(self.hinstance as isize) {
            win32_handle.hinstance = Some(hinst_nz);
        }

        let raw_display = RawDisplayHandle::Windows(WindowsDisplayHandle::new());
        let raw_window = RawWindowHandle::Win32(win32_handle);
        let physical_extent = query_client_extent(hwnd);
        let scale_factor = self.window_scale_factor(id)?;

        Ok(SurfaceTarget::from_raw(
            raw_display,
            raw_window,
            physical_extent,
            scale_factor,
        ))
    }

    pub fn request_exit(&mut self, exit_code: i32) {
        self.exit_requested = Some(exit_code);
    }

    pub fn set_gamepad_rumble(
        &mut self,
        gamepad_id: u32,
        low_frequency: f32,
        high_frequency: f32,
    ) -> PlatformResult<()> {
        let _ = self
            .xinput
            .set_rumble(gamepad_id, low_frequency, high_frequency);
        Ok(())
    }

    pub fn pump_events(&mut self, out_events: &mut PlatformEvents) -> PumpStatus {
        if let Some(exit_code) = self.exit_requested {
            return PumpStatus::ExitRequested { exit_code };
        }

        let mut msg = Msg {
            hwnd: null_mut(),
            message: 0,
            w_param: 0,
            l_param: 0,
            time: 0,
            pt: Point::default(),
        };

        unsafe {
            while PeekMessageW(&mut msg, null_mut(), 0, 0, PM_REMOVE) != 0 {
                if msg.message == WM_QUIT {
                    let code = msg.w_param as i32;
                    self.exit_requested = Some(code);
                    break;
                }
                let _ = TranslateMessage(&msg);
                let _ = DispatchMessageW(&msg);
            }
        }

        let mut count = 0;
        let mut rescan_requested = false;
        let mut focus_changed = None;
        WIN32_PUMP_STATE.with(|state| {
            let mut s = state.borrow_mut();
            count = s.window_events.len() + s.input_events.len();
            out_events.window_events.append(&mut s.window_events);
            out_events.input_events.append(&mut s.input_events);
            rescan_requested = std::mem::take(&mut s.gamepad_rescan_requested);
            focus_changed = s.focus_changed.take();
        });

        if let Some(focused) = focus_changed {
            self.xinput.on_focus_changed(focused);
        }
        if rescan_requested {
            self.xinput.request_rescan();
        }
        let before_xinput = out_events.input_events.len();
        self.xinput.poll(&mut out_events.input_events);
        count += out_events.input_events.len() - before_xinput;

        if let Some(exit_code) = self.exit_requested {
            PumpStatus::ExitRequested { exit_code }
        } else {
            PumpStatus::Running {
                events_dispatched: count,
            }
        }
    }
}

impl Drop for Win32Platform {
    fn drop(&mut self) {
        unsafe {
            let _ = ClipCursor(null());
        }
        for slot in &mut self.windows {
            if let Some(hwnd) = slot.hwnd.take() {
                unsafe {
                    let _ = DestroyWindow(hwnd);
                }
                WIN32_PUMP_STATE.with(|state| {
                    state.borrow_mut().hwnd_routes.remove(&(hwnd as isize));
                });
            }
        }
    }
}

fn query_client_extent(hwnd: Hwnd) -> PhysicalExtent {
    let mut rect = Rect::default();
    if unsafe { GetClientRect(hwnd, &mut rect) } != 0 {
        PhysicalExtent {
            width: (rect.right - rect.left).max(0) as u32,
            height: (rect.bottom - rect.top).max(0) as u32,
        }
    } else {
        PhysicalExtent::default()
    }
}

unsafe extern "system" fn replicant_wnd_proc(
    hwnd: Hwnd,
    msg: Uint,
    wparam: Wparam,
    lparam: Lparam,
) -> Lresult {
    let route = WIN32_PUMP_STATE.with(|state| state.borrow().hwnd_routes.get(&(hwnd as isize)).copied());

    let Some(route) = route else {
        // Before `hwnd_routes` registration completes during `CreateWindowExW`, handle raw input or defer.
        return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    };

    match msg {
        WM_CLOSE => {
            WIN32_PUMP_STATE.with(|state| {
                state
                    .borrow_mut()
                    .window_events
                    .push(WindowEvent::CloseRequested {
                        window: route.window_id,
                    });
            });
            0
        }
        WM_DESTROY => {
            WIN32_PUMP_STATE.with(|state| {
                state
                    .borrow_mut()
                    .window_events
                    .push(WindowEvent::Destroyed {
                        window: route.window_id,
                    });
            });
            0
        }
        WM_SIZE => {
            let width = (lparam & 0xFFFF) as u16 as u32;
            let height = ((lparam >> 16) & 0xFFFF) as u16 as u32;
            let new_extent = PhysicalExtent::new(width, height);
            WIN32_PUMP_STATE.with(|state| {
                let mut s = state.borrow_mut();
                if let Some(entry) = s.hwnd_routes.get_mut(&(hwnd as isize))
                    && entry.physical_extent != new_extent
                {
                    entry.physical_extent = new_extent;
                    s.window_events.push(WindowEvent::Resized {
                        window: route.window_id,
                        physical_extent: new_extent,
                    });
                }
            });
            0
        }
        WM_DPICHANGED => {
            let new_dpi = (wparam & 0xFFFF) as u32;
            let scale_factor = (new_dpi.max(1) as f64) / 96.0;
            let suggested = lparam as *const Rect;
            if !suggested.is_null() {
                let r = unsafe { *suggested };
                unsafe {
                    let _ = SetWindowPos(
                        hwnd,
                        null_mut(),
                        r.left,
                        r.top,
                        (r.right - r.left).max(1),
                        (r.bottom - r.top).max(1),
                        SWP_NOZORDER | SWP_NOACTIVATE,
                    );
                }
            }
            let physical_extent = query_client_extent(hwnd);
            WIN32_PUMP_STATE.with(|state| {
                let mut s = state.borrow_mut();
                if let Some(entry) = s.hwnd_routes.get_mut(&(hwnd as isize)) {
                    entry.scale_factor = scale_factor;
                    entry.physical_extent = physical_extent;
                }
                s.window_events.push(WindowEvent::ScaleFactorChanged {
                    window: route.window_id,
                    scale_factor,
                    physical_extent,
                });
            });
            0
        }
        WM_SETFOCUS | WM_KILLFOCUS => {
            let focused = msg == WM_SETFOCUS;
            WIN32_PUMP_STATE.with(|state| {
                let mut s = state.borrow_mut();
                s.focus_changed = Some(focused);
                s.hid_gamepads.on_focus_changed(focused);
                s.window_events.push(WindowEvent::Focused {
                    window: route.window_id,
                    focused,
                });
            });
            0
        }
        WM_DEVICECHANGE => {
            if wparam == DBT_DEVNODES_CHANGED {
                WIN32_PUMP_STATE.with(|state| {
                    state.borrow_mut().gamepad_rescan_requested = true;
                });
            }
            unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
        }
        WM_INPUT_DEVICE_CHANGE => {
            let h_device = lparam as *mut c_void;
            WIN32_PUMP_STATE.with(|state| {
                let mut s = state.borrow_mut();
                let ThreadPumpQueues {
                    hid_gamepads,
                    input_events,
                    ..
                } = &mut *s;
                match wparam {
                    GIDC_ARRIVAL => hid_gamepads.on_device_arrival(h_device, input_events),
                    GIDC_REMOVAL => hid_gamepads.on_device_removal(h_device, input_events),
                    _ => {}
                }
            });
            0
        }
        WM_PAINT => {
            unsafe {
                let _ = ValidateRect(hwnd, null());
            }
            WIN32_PUMP_STATE.with(|state| {
                state
                    .borrow_mut()
                    .window_events
                    .push(WindowEvent::RedrawRequested {
                        window: route.window_id,
                    });
            });
            0
        }
        WM_KEYDOWN | WM_SYSKEYDOWN | WM_KEYUP | WM_SYSKEYUP => {
            let pressed = msg == WM_KEYDOWN || msg == WM_SYSKEYDOWN;
            let scancode = ((lparam >> 16) & 0xFF) as u16;
            let extended = ((lparam >> 24) & 1) != 0;
            let repeat = pressed && ((lparam >> 30) & 1) != 0;
            let physical_key = win32_scancode_to_keycode(scancode, extended);

            WIN32_PUMP_STATE.with(|state| {
                state.borrow_mut().input_events.push(InputEvent::Key {
                    window: route.window_id,
                    physical_key,
                    pressed,
                    repeat,
                });
            });

            if (msg == WM_SYSKEYDOWN || msg == WM_SYSKEYUP) && wparam == VK_F4 {
                return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
            }
            0
        }
        WM_CHAR => {
            if let Some(ch) = char::from_u32(wparam as u32)
                && !ch.is_control()
            {
                WIN32_PUMP_STATE.with(|state| {
                    state
                        .borrow_mut()
                        .input_events
                        .push(InputEvent::CharCommitted {
                            window: route.window_id,
                            character: ch,
                        });
                });
            }
            0
        }
        WM_MOUSEMOVE => {
            let px = (lparam & 0xFFFF) as i16 as f32;
            let py = ((lparam >> 16) & 0xFFFF) as i16 as f32;
            let scale = route.scale_factor.max(0.01) as f32;
            WIN32_PUMP_STATE.with(|state| {
                state
                    .borrow_mut()
                    .input_events
                    .push(InputEvent::CursorMoved {
                        window: route.window_id,
                        physical_position: [px, py],
                        logical_position: [px / scale, py / scale],
                    });
            });
            0
        }
        WM_LBUTTONDOWN | WM_LBUTTONUP | WM_RBUTTONDOWN | WM_RBUTTONUP | WM_MBUTTONDOWN
        | WM_MBUTTONUP | WM_XBUTTONDOWN | WM_XBUTTONUP => {
            let (button, pressed) = match msg {
                WM_LBUTTONDOWN => (MouseButton::Left, true),
                WM_LBUTTONUP => (MouseButton::Left, false),
                WM_RBUTTONDOWN => (MouseButton::Right, true),
                WM_RBUTTONUP => (MouseButton::Right, false),
                WM_MBUTTONDOWN => (MouseButton::Middle, true),
                WM_MBUTTONUP => (MouseButton::Middle, false),
                WM_XBUTTONDOWN | WM_XBUTTONUP => {
                    let xbtn = ((wparam >> 16) & 0xFFFF) as u16;
                    let mapped = if xbtn == 1 {
                        MouseButton::Back
                    } else {
                        MouseButton::Forward
                    };
                    (mapped, msg == WM_XBUTTONDOWN)
                }
                _ => (MouseButton::Other(0), false),
            };

            unsafe {
                if pressed {
                    let _ = SetCapture(hwnd);
                } else {
                    let _ = ReleaseCapture();
                }
            }

            WIN32_PUMP_STATE.with(|state| {
                state
                    .borrow_mut()
                    .input_events
                    .push(InputEvent::MouseButton {
                        window: route.window_id,
                        button,
                        pressed,
                    });
            });
            0
        }
        WM_MOUSEWHEEL | WM_MOUSEHWHEEL => {
            let ticks = (((wparam >> 16) & 0xFFFF) as i16 as f32) / 120.0;
            let delta = if msg == WM_MOUSEWHEEL {
                [0.0, ticks]
            } else {
                [ticks, 0.0]
            };
            WIN32_PUMP_STATE.with(|state| {
                state
                    .borrow_mut()
                    .input_events
                    .push(InputEvent::MouseWheel {
                        window: route.window_id,
                        delta,
                    });
            });
            0
        }
        WM_INPUT => {
            let header_size = std::mem::size_of::<RawInputHeader>();
            let mut size: Uint = 0;
            let query = unsafe {
                GetRawInputData(
                    lparam as Hrawinput,
                    RID_INPUT,
                    null_mut(),
                    &mut size,
                    header_size as Uint,
                )
            };
            if query != u32::MAX && (size as usize) >= header_size {
                WIN32_PUMP_STATE.with(|state| {
                    let mut s = state.borrow_mut();
                    let ThreadPumpQueues {
                        raw_input_scratch,
                        hid_gamepads,
                        input_events,
                        ..
                    } = &mut *s;
                    if raw_input_scratch.len() < size as usize {
                        raw_input_scratch.resize(size as usize, 0);
                    }
                    let copied = unsafe {
                        GetRawInputData(
                            lparam as Hrawinput,
                            RID_INPUT,
                            raw_input_scratch.as_mut_ptr().cast::<c_void>(),
                            &mut size,
                            header_size as Uint,
                        )
                    };
                    if copied == u32::MAX || (copied as usize) < header_size {
                        return;
                    }
                    let header = unsafe {
                        std::ptr::read_unaligned(
                            raw_input_scratch.as_ptr().cast::<RawInputHeader>(),
                        )
                    };
                    match header.dw_type {
                        RIM_TYPEMOUSE
                            if (copied as usize) >= std::mem::size_of::<RawInputMousePacket>() =>
                        {
                            let raw = unsafe {
                                std::ptr::read_unaligned(
                                    raw_input_scratch.as_ptr().cast::<RawInputMousePacket>(),
                                )
                            };
                            if (raw.mouse.us_flags & MOUSE_MOVE_ABSOLUTE) == 0
                                && (raw.mouse.l_last_x != 0 || raw.mouse.l_last_y != 0)
                            {
                                input_events.push(InputEvent::RawMouseMotion {
                                    delta: [raw.mouse.l_last_x as f32, raw.mouse.l_last_y as f32],
                                });
                            }
                        }
                        RIM_TYPEHID if (copied as usize) >= header_size + 8 => {
                            let dw_size_hid = u32::from_ne_bytes(
                                raw_input_scratch[header_size..header_size + 4]
                                    .try_into()
                                    .unwrap(),
                            ) as usize;
                            let dw_count = u32::from_ne_bytes(
                                raw_input_scratch[header_size + 4..header_size + 8]
                                    .try_into()
                                    .unwrap(),
                            ) as usize;
                            let hid_data = &raw_input_scratch[header_size + 8..copied as usize];
                            hid_gamepads.process_raw_hid_packet(
                                header.h_device,
                                dw_size_hid,
                                dw_count,
                                hid_data,
                                input_events,
                            );
                        }
                        _ => {}
                    }
                });
            }
            0
        }
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

fn win32_scancode_to_keycode(scancode: u16, extended: bool) -> KeyCode {
    if extended {
        return match scancode {
            0x1C => KeyCode::Enter,
            0x1D => KeyCode::ControlRight,
            0x38 => KeyCode::AltRight,
            0x48 => KeyCode::ArrowUp,
            0x50 => KeyCode::ArrowDown,
            0x4B => KeyCode::ArrowLeft,
            0x4D => KeyCode::ArrowRight,
            0x47 => KeyCode::Home,
            0x4F => KeyCode::End,
            0x49 => KeyCode::PageUp,
            0x51 => KeyCode::PageDown,
            0x52 => KeyCode::Insert,
            0x53 => KeyCode::Delete,
            0x5B => KeyCode::SuperLeft,
            0x5C => KeyCode::SuperRight,
            other => KeyCode::Unknown(0xE000 | other),
        };
    }

    match scancode {
        0x01 => KeyCode::Escape,
        0x02 => KeyCode::Digit1,
        0x03 => KeyCode::Digit2,
        0x04 => KeyCode::Digit3,
        0x05 => KeyCode::Digit4,
        0x06 => KeyCode::Digit5,
        0x07 => KeyCode::Digit6,
        0x08 => KeyCode::Digit7,
        0x09 => KeyCode::Digit8,
        0x0A => KeyCode::Digit9,
        0x0B => KeyCode::Digit0,
        0x0C => KeyCode::Minus,
        0x0D => KeyCode::Equal,
        0x1A => KeyCode::BracketLeft,
        0x1B => KeyCode::BracketRight,
        0x27 => KeyCode::Semicolon,
        0x28 => KeyCode::Quote,
        0x29 => KeyCode::Backquote,
        0x2B => KeyCode::Backslash,
        0x33 => KeyCode::Comma,
        0x34 => KeyCode::Period,
        0x35 => KeyCode::Slash,
        0x3A => KeyCode::CapsLock,
        0x0E => KeyCode::Backspace,
        0x0F => KeyCode::Tab,
        0x10 => KeyCode::KeyQ,
        0x11 => KeyCode::KeyW,
        0x12 => KeyCode::KeyE,
        0x13 => KeyCode::KeyR,
        0x14 => KeyCode::KeyT,
        0x15 => KeyCode::KeyY,
        0x16 => KeyCode::KeyU,
        0x17 => KeyCode::KeyI,
        0x18 => KeyCode::KeyO,
        0x19 => KeyCode::KeyP,
        0x1C => KeyCode::Enter,
        0x1D => KeyCode::ControlLeft,
        0x1E => KeyCode::KeyA,
        0x1F => KeyCode::KeyS,
        0x20 => KeyCode::KeyD,
        0x21 => KeyCode::KeyF,
        0x22 => KeyCode::KeyG,
        0x23 => KeyCode::KeyH,
        0x24 => KeyCode::KeyJ,
        0x25 => KeyCode::KeyK,
        0x26 => KeyCode::KeyL,
        0x2A => KeyCode::ShiftLeft,
        0x2C => KeyCode::KeyZ,
        0x2D => KeyCode::KeyX,
        0x2E => KeyCode::KeyC,
        0x2F => KeyCode::KeyV,
        0x30 => KeyCode::KeyB,
        0x31 => KeyCode::KeyN,
        0x32 => KeyCode::KeyM,
        0x36 => KeyCode::ShiftRight,
        0x38 => KeyCode::AltLeft,
        0x39 => KeyCode::Space,
        0x3B => KeyCode::F1,
        0x3C => KeyCode::F2,
        0x3D => KeyCode::F3,
        0x3E => KeyCode::F4,
        0x3F => KeyCode::F5,
        0x40 => KeyCode::F6,
        0x41 => KeyCode::F7,
        0x42 => KeyCode::F8,
        0x43 => KeyCode::F9,
        0x44 => KeyCode::F10,
        0x57 => KeyCode::F11,
        0x58 => KeyCode::F12,
        other => KeyCode::Unknown(other),
    }
}
