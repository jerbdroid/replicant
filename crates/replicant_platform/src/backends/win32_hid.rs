use std::collections::HashMap;
use std::ffi::c_void;

use crate::event::InputEvent;
use crate::input::{GamepadAxis, GamepadButton};

type Hmodule = *mut c_void;
type Handle = *mut c_void;
type Uint = u32;
type Bool = i32;
type NtStatus = i32;

windows_link::link!("kernel32.dll" "system" fn LoadLibraryW(lpLibFileName: *const u16) -> Hmodule);
windows_link::link!("kernel32.dll" "system" fn GetProcAddress(hModule: Hmodule, lpProcName: *const u8) -> *const c_void);
windows_link::link!("kernel32.dll" "system" fn FreeLibrary(hLibModule: Hmodule) -> Bool);
windows_link::link!("user32.dll" "system" fn GetRawInputDeviceInfoW(
    hdevice: Handle,
    uicommand: Uint,
    pdata: *mut c_void,
    pcbsize: *mut Uint
) -> Uint);

pub(crate) const HID_GAMEPAD_ID_BASE: u32 = 4;

const RIDI_PREPARSEDDATA: Uint = 0x2000_0005;
const RIDI_DEVICENAME: Uint = 0x2000_0007;
const RIDI_DEVICEINFO: Uint = 0x2000_000b;
const RIM_TYPEHID: u32 = 2;

const HID_USAGE_PAGE_GENERIC: u16 = 0x01;
const HID_USAGE_PAGE_BUTTON: u16 = 0x09;
const HID_USAGE_GENERIC_JOYSTICK: u16 = 0x04;
const HID_USAGE_GENERIC_GAMEPAD: u16 = 0x05;

const HID_USAGE_X: u16 = 0x30;
const HID_USAGE_Y: u16 = 0x31;
const HID_USAGE_Z: u16 = 0x32;
const HID_USAGE_RX: u16 = 0x33;
const HID_USAGE_RY: u16 = 0x34;
const HID_USAGE_RZ: u16 = 0x35;
const HID_USAGE_HAT_SWITCH: u16 = 0x39;

const HIDP_INPUT: i32 = 0;
const HIDP_STATUS_SUCCESS: NtStatus = 0x0011_0000;
const AXIS_EPSILON: f32 = 1e-4;

const VID_SONY: u32 = 0x054C;
const VID_NINTENDO: u32 = 0x057E;
const PID_SWITCH_PRO: u32 = 0x2009;

// Canonical 14-bit button mask matching XInput bit positions for uniform diffing.
const BTN_DPAD_UP: u16 = 0x0001;
const BTN_DPAD_DOWN: u16 = 0x0002;
const BTN_DPAD_LEFT: u16 = 0x0004;
const BTN_DPAD_RIGHT: u16 = 0x0008;
const BTN_START: u16 = 0x0010;
const BTN_SELECT: u16 = 0x0020;
const BTN_LEFT_THUMB: u16 = 0x0040;
const BTN_RIGHT_THUMB: u16 = 0x0080;
const BTN_LEFT_BUMPER: u16 = 0x0100;
const BTN_RIGHT_BUMPER: u16 = 0x0200;
const BTN_SOUTH: u16 = 0x1000;
const BTN_EAST: u16 = 0x2000;
const BTN_WEST: u16 = 0x4000;
const BTN_NORTH: u16 = 0x8000;

const BUTTON_MASK_MAP: [(u16, GamepadButton); 14] = [
    (BTN_DPAD_UP, GamepadButton::DPadUp),
    (BTN_DPAD_DOWN, GamepadButton::DPadDown),
    (BTN_DPAD_LEFT, GamepadButton::DPadLeft),
    (BTN_DPAD_RIGHT, GamepadButton::DPadRight),
    (BTN_START, GamepadButton::Start),
    (BTN_SELECT, GamepadButton::Select),
    (BTN_LEFT_THUMB, GamepadButton::LeftThumb),
    (BTN_RIGHT_THUMB, GamepadButton::RightThumb),
    (BTN_LEFT_BUMPER, GamepadButton::LeftBumper),
    (BTN_RIGHT_BUMPER, GamepadButton::RightBumper),
    (BTN_SOUTH, GamepadButton::South),
    (BTN_EAST, GamepadButton::East),
    (BTN_WEST, GamepadButton::West),
    (BTN_NORTH, GamepadButton::North),
];

const GAMEPAD_AXES: [GamepadAxis; 6] = [
    GamepadAxis::LeftStickX,
    GamepadAxis::LeftStickY,
    GamepadAxis::RightStickX,
    GamepadAxis::RightStickY,
    GamepadAxis::LeftTrigger,
    GamepadAxis::RightTrigger,
];

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RidDeviceInfoHid {
    dw_vendor_id: u32,
    dw_product_id: u32,
    dw_version_number: u32,
    us_usage_page: u16,
    us_usage: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RidDeviceInfo {
    cb_size: u32,
    dw_type: u32,
    hid: RidDeviceInfoHid,
    _union_pad: [u32; 2], // Matches 24-byte RID_DEVICE_INFO_KEYBOARD union size on Windows
}

const _: () = assert!(std::mem::size_of::<RidDeviceInfo>() == 32);

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct HidpCaps {
    usage: u16,
    usage_page: u16,
    input_report_byte_length: u16,
    output_report_byte_length: u16,
    feature_report_byte_length: u16,
    reserved: [u16; 17],
    number_link_collection_nodes: u16,
    number_input_button_caps: u16,
    number_input_value_caps: u16,
    number_input_data_indices: u16,
    number_output_button_caps: u16,
    number_output_value_caps: u16,
    number_output_data_indices: u16,
    number_feature_button_caps: u16,
    number_feature_value_caps: u16,
    number_feature_data_indices: u16,
}

const _: () = assert!(std::mem::size_of::<HidpCaps>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct HidpValueCaps {
    usage_page: u16,
    report_id: u8,
    is_alias: u8,
    bit_field: u16,
    link_collection: u16,
    link_usage: u16,
    link_usage_page: u16,
    is_range: u8,
    is_string_range: u8,
    is_designator_range: u8,
    is_absolute: u8,
    has_null: u8,
    reserved: u8,
    bit_size: u16,
    report_count: u16,
    reserved2: [u16; 5],
    units_exp: u32,
    units: u32,
    logical_min: i32,
    logical_max: i32,
    physical_min: i32,
    physical_max: i32,
    usage_min_or_usage: u16,
    usage_max_or_reserved1: u16,
    _tail: [u16; 6],
}

const _: () = assert!(std::mem::size_of::<HidpValueCaps>() == 72);

type HidPGetCapsFn = unsafe extern "system" fn(*const c_void, *mut HidpCaps) -> NtStatus;
type HidPGetValueCapsFn =
    unsafe extern "system" fn(i32, *mut HidpValueCaps, *mut u16, *const c_void) -> NtStatus;
type HidPGetUsagesFn = unsafe extern "system" fn(
    i32,
    u16,
    u16,
    *mut u16,
    *mut u32,
    *const c_void,
    *const u8,
    u32,
) -> NtStatus;
type HidPGetUsageValueFn = unsafe extern "system" fn(
    i32,
    u16,
    u16,
    u16,
    *mut u32,
    *const c_void,
    *const u8,
    u32,
) -> NtStatus;

struct HidDll {
    module: Hmodule,
    get_caps: HidPGetCapsFn,
    get_value_caps: HidPGetValueCapsFn,
    get_usages: HidPGetUsagesFn,
    get_usage_value: HidPGetUsageValueFn,
}

impl HidDll {
    fn load() -> Option<Self> {
        let wide: Vec<u16> = "hid.dll".encode_utf16().chain(std::iter::once(0)).collect();
        let module = unsafe { LoadLibraryW(wide.as_ptr()) };
        if module.is_null() {
            return None;
        }
        let get_caps = unsafe { GetProcAddress(module, b"HidP_GetCaps\0".as_ptr()) };
        let get_value_caps = unsafe { GetProcAddress(module, b"HidP_GetValueCaps\0".as_ptr()) };
        let get_usages = unsafe { GetProcAddress(module, b"HidP_GetUsages\0".as_ptr()) };
        let get_usage_value = unsafe { GetProcAddress(module, b"HidP_GetUsageValue\0".as_ptr()) };
        if get_caps.is_null()
            || get_value_caps.is_null()
            || get_usages.is_null()
            || get_usage_value.is_null()
        {
            unsafe {
                let _ = FreeLibrary(module);
            }
            return None;
        }
        Some(Self {
            module,
            get_caps: unsafe { std::mem::transmute(get_caps) },
            get_value_caps: unsafe { std::mem::transmute(get_value_caps) },
            get_usages: unsafe { std::mem::transmute(get_usages) },
            get_usage_value: unsafe { std::mem::transmute(get_usage_value) },
        })
    }
}

impl Drop for HidDll {
    fn drop(&mut self) {
        if !self.module.is_null() {
            unsafe {
                let _ = FreeLibrary(self.module);
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HidControllerProfile {
    SonyPlayStation,
    NintendoSwitchPro,
    Generic,
}

impl HidControllerProfile {
    pub fn from_vid_pid(vendor_id: u32, product_id: u32) -> Self {
        match (vendor_id, product_id) {
            (VID_SONY, 0x05C4 | 0x09CC | 0x0BA0 | 0x0CE6 | 0x0DF2) => Self::SonyPlayStation,
            (VID_NINTENDO, PID_SWITCH_PRO) => Self::NintendoSwitchPro,
            _ => Self::Generic,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct HidAxisDescriptor {
    usage: u16,
    logical_min: i32,
    logical_max: i32,
    bit_size: u16,
}

struct HidDeviceSlot {
    gamepad_id: u32,
    profile: HidControllerProfile,
    preparsed_data: Vec<u8>,
    axes: Vec<HidAxisDescriptor>,
    has_hat_switch: bool,
    hat_min: i32,
    last_buttons: u16,
    last_axes: [f32; 6],
}

impl HidDeviceSlot {
    fn reset_inputs(&mut self) {
        self.last_buttons = 0;
        self.last_axes = [0.0; 6];
    }
}

pub(crate) struct HidGamepadManager {
    dll: Option<HidDll>,
    devices: HashMap<isize, HidDeviceSlot>,
    next_id: u32,
    free_ids: Vec<u32>,
    has_focus: bool,
    usage_scratch: Vec<u16>,
}

impl HidGamepadManager {
    pub fn new() -> Self {
        Self {
            dll: HidDll::load(),
            devices: HashMap::new(),
            next_id: HID_GAMEPAD_ID_BASE,
            free_ids: Vec::new(),
            has_focus: true,
            usage_scratch: vec![0u16; 64],
        }
    }

    pub fn on_focus_changed(&mut self, focused: bool) {
        if self.has_focus == focused {
            return;
        }
        self.has_focus = focused;
        if !focused {
            for dev in self.devices.values_mut() {
                dev.reset_inputs();
            }
        }
    }

    pub fn on_device_arrival(&mut self, h_device: Handle, out_events: &mut Vec<InputEvent>) {
        if h_device.is_null() || self.devices.contains_key(&(h_device as isize)) {
            return;
        }
        let Some(dll) = &self.dll else {
            return;
        };

        // 1. Inspect VID/PID and HID usage page/usage.
        let mut info = RidDeviceInfo {
            cb_size: std::mem::size_of::<RidDeviceInfo>() as u32,
            dw_type: 0,
            hid: RidDeviceInfoHid::default(),
            _union_pad: [0; 2],
        };
        let mut info_size = std::mem::size_of::<RidDeviceInfo>() as Uint;
        let res = unsafe {
            GetRawInputDeviceInfoW(
                h_device,
                RIDI_DEVICEINFO,
                (&mut info as *mut RidDeviceInfo).cast::<c_void>(),
                &mut info_size,
            )
        };
        if res == u32::MAX || info.dw_type != RIM_TYPEHID {
            return;
        }
        if info.hid.us_usage_page != HID_USAGE_PAGE_GENERIC
            || (info.hid.us_usage != HID_USAGE_GENERIC_GAMEPAD
                && info.hid.us_usage != HID_USAGE_GENERIC_JOYSTICK)
        {
            return;
        }

        // 2. Query device path and filter out XInput controllers ("IG_") to prevent duplicates.
        if let Some(name) = query_device_name(h_device)
            && is_xinput_device_path(&name)
        {
            return;
        }

        // 3. Query preparsed HID report descriptor.
        let Some(preparsed_data) = query_preparsed_data(h_device) else {
            return;
        };

        let mut caps = HidpCaps::default();
        let status = unsafe { (dll.get_caps)(preparsed_data.as_ptr().cast::<c_void>(), &mut caps) };
        if status != HIDP_STATUS_SUCCESS {
            return;
        }

        // 4. Discover analog axis value caps and optional hat switch.
        let mut axes = Vec::new();
        let mut has_hat_switch = false;
        let mut hat_min = 0;

        if caps.number_input_value_caps > 0 {
            let mut count = caps.number_input_value_caps;
            let mut value_caps = vec![HidpValueCaps::default(); count as usize];
            let vc_status = unsafe {
                (dll.get_value_caps)(
                    HIDP_INPUT,
                    value_caps.as_mut_ptr(),
                    &mut count,
                    preparsed_data.as_ptr().cast::<c_void>(),
                )
            };
            if vc_status == HIDP_STATUS_SUCCESS {
                for vc in &value_caps[..count as usize] {
                    if vc.usage_page != HID_USAGE_PAGE_GENERIC {
                        continue;
                    }
                    let u_start = vc.usage_min_or_usage;
                    let u_end = if vc.is_range != 0 {
                        vc.usage_max_or_reserved1
                    } else {
                        u_start
                    };
                    for usage in u_start..=u_end {
                        if usage == HID_USAGE_HAT_SWITCH {
                            has_hat_switch = true;
                            hat_min = vc.logical_min;
                        } else if matches!(
                            usage,
                            HID_USAGE_X
                                | HID_USAGE_Y
                                | HID_USAGE_Z
                                | HID_USAGE_RX
                                | HID_USAGE_RY
                                | HID_USAGE_RZ
                        ) {
                            axes.push(HidAxisDescriptor {
                                usage,
                                logical_min: vc.logical_min,
                                logical_max: vc.logical_max,
                                bit_size: vc.bit_size,
                            });
                        }
                    }
                }
            }
        }

        let gamepad_id = self.alloc_id();
        let profile =
            HidControllerProfile::from_vid_pid(info.hid.dw_vendor_id, info.hid.dw_product_id);

        self.devices.insert(
            h_device as isize,
            HidDeviceSlot {
                gamepad_id,
                profile,
                preparsed_data,
                axes,
                has_hat_switch,
                hat_min,
                last_buttons: 0,
                last_axes: [0.0; 6],
            },
        );
        out_events.push(InputEvent::GamepadConnected { gamepad_id });
    }

    pub fn on_device_removal(&mut self, h_device: Handle, out_events: &mut Vec<InputEvent>) {
        if let Some(slot) = self.devices.remove(&(h_device as isize)) {
            self.free_ids.push(slot.gamepad_id);
            out_events.push(InputEvent::GamepadDisconnected {
                gamepad_id: slot.gamepad_id,
            });
        }
    }

    pub fn process_raw_hid_packet(
        &mut self,
        h_device: Handle,
        dw_size_hid: usize,
        dw_count: usize,
        raw_data: &[u8],
        out_events: &mut Vec<InputEvent>,
    ) {
        if !self.has_focus || dw_size_hid == 0 || dw_count == 0 {
            return;
        }
        let Some(dll) = &self.dll else {
            return;
        };
        let Some(slot) = self.devices.get_mut(&(h_device as isize)) else {
            return;
        };

        let preparsed_ptr = slot.preparsed_data.as_ptr().cast::<c_void>();

        for report_idx in 0..dw_count {
            let start = report_idx * dw_size_hid;
            let end = start + dw_size_hid;
            if end > raw_data.len() {
                break;
            }
            let report = &raw_data[start..end];

            // 1. Query pressed HID buttons (usage page 0x09).
            let mut usage_len = self.usage_scratch.len() as u32;
            let status = unsafe {
                (dll.get_usages)(
                    HIDP_INPUT,
                    HID_USAGE_PAGE_BUTTON,
                    0,
                    self.usage_scratch.as_mut_ptr(),
                    &mut usage_len,
                    preparsed_ptr,
                    report.as_ptr(),
                    report.len() as u32,
                )
            };
            let pressed_usages = if status == HIDP_STATUS_SUCCESS {
                &self.usage_scratch[..usage_len as usize]
            } else {
                &[]
            };

            let mut buttons = map_hid_buttons(slot.profile, pressed_usages);
            let mut axes = [0.0_f32; 6];

            // 2. Query hat switch (D-Pad).
            if slot.has_hat_switch {
                let mut hat_raw: u32 = 0;
                let hat_status = unsafe {
                    (dll.get_usage_value)(
                        HIDP_INPUT,
                        HID_USAGE_PAGE_GENERIC,
                        0,
                        HID_USAGE_HAT_SWITCH,
                        &mut hat_raw,
                        preparsed_ptr,
                        report.as_ptr(),
                        report.len() as u32,
                    )
                };
                if hat_status == HIDP_STATUS_SUCCESS {
                    let hat_dir = (hat_raw as i32) - slot.hat_min;
                    buttons |= hat_switch_to_dpad_mask(hat_dir);
                }
            }

            // 3. Query analog axes and map by controller profile.
            for desc in &slot.axes {
                let mut raw_u32: u32 = 0;
                let val_status = unsafe {
                    (dll.get_usage_value)(
                        HIDP_INPUT,
                        HID_USAGE_PAGE_GENERIC,
                        0,
                        desc.usage,
                        &mut raw_u32,
                        preparsed_ptr,
                        report.as_ptr(),
                        report.len() as u32,
                    )
                };
                if val_status != HIDP_STATUS_SUCCESS {
                    continue;
                }
                let raw_i32 = decode_hid_value(raw_u32, desc.logical_min, desc.bit_size);
                apply_hid_axis(
                    slot.profile,
                    desc.usage,
                    raw_i32,
                    desc.logical_min,
                    desc.logical_max,
                    &mut axes,
                );
            }

            // Digital triggers on Nintendo Switch Pro (usages 7 = ZL, 8 = ZR).
            if slot.profile == HidControllerProfile::NintendoSwitchPro {
                if pressed_usages.contains(&7) {
                    axes[GamepadAxis::LeftTrigger as usize] = 1.0;
                }
                if pressed_usages.contains(&8) {
                    axes[GamepadAxis::RightTrigger as usize] = 1.0;
                }
            }

            diff_hid_state(
                slot.gamepad_id,
                &mut slot.last_buttons,
                &mut slot.last_axes,
                buttons,
                axes,
                out_events,
            );
        }
    }

    fn alloc_id(&mut self) -> u32 {
        if let Some(id) = self.free_ids.pop() {
            id
        } else {
            let id = self.next_id;
            self.next_id += 1;
            id
        }
    }
}

fn query_device_name(h_device: Handle) -> Option<String> {
    let mut chars: Uint = 0;
    let res = unsafe {
        GetRawInputDeviceInfoW(h_device, RIDI_DEVICENAME, std::ptr::null_mut(), &mut chars)
    };
    if res == u32::MAX || chars == 0 {
        return None;
    }
    let mut buf = vec![0u16; chars as usize];
    let copied = unsafe {
        GetRawInputDeviceInfoW(
            h_device,
            RIDI_DEVICENAME,
            buf.as_mut_ptr().cast::<c_void>(),
            &mut chars,
        )
    };
    if copied == u32::MAX {
        return None;
    }
    let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    Some(String::from_utf16_lossy(&buf[..end]))
}

fn query_preparsed_data(h_device: Handle) -> Option<Vec<u8>> {
    let mut bytes: Uint = 0;
    let res = unsafe {
        GetRawInputDeviceInfoW(
            h_device,
            RIDI_PREPARSEDDATA,
            std::ptr::null_mut(),
            &mut bytes,
        )
    };
    if res == u32::MAX || bytes == 0 {
        return None;
    }
    let mut buf = vec![0u8; bytes as usize];
    let copied = unsafe {
        GetRawInputDeviceInfoW(
            h_device,
            RIDI_PREPARSEDDATA,
            buf.as_mut_ptr().cast::<c_void>(),
            &mut bytes,
        )
    };
    if copied == u32::MAX {
        return None;
    }
    Some(buf)
}

/// Returns `true` if a Win32 Raw Input HID device path belongs to an XInput controller (`IG_`).
pub(crate) fn is_xinput_device_path(path: &str) -> bool {
    path.as_bytes()
        .windows(3)
        .any(|w| w[0].eq_ignore_ascii_case(&b'I') && w[1].eq_ignore_ascii_case(&b'G') && w[2] == b'_')
}

pub(crate) fn decode_hid_value(raw: u32, logical_min: i32, bit_size: u16) -> i32 {
    if logical_min < 0 && bit_size > 0 && bit_size < 32 {
        let sign_bit = 1u32 << (bit_size - 1);
        if (raw & sign_bit) != 0 {
            let mask = !((1u32 << bit_size) - 1);
            return (raw | mask) as i32;
        }
    }
    raw as i32
}

pub(crate) fn normalize_hid_range_signed(val: i32, min: i32, max: i32, invert: bool) -> f32 {
    if max <= min {
        return 0.0;
    }
    let norm = ((val - min) as f32 / (max - min) as f32) * 2.0 - 1.0;
    let clamped = norm.clamp(-1.0, 1.0);
    if invert { -clamped } else { clamped }
}

pub(crate) fn normalize_hid_range_unsigned(val: i32, min: i32, max: i32) -> f32 {
    if max <= min {
        return 0.0;
    }
    ((val - min) as f32 / (max - min) as f32).clamp(0.0, 1.0)
}

pub(crate) fn hat_switch_to_dpad_mask(hat_dir: i32) -> u16 {
    match hat_dir {
        0 => BTN_DPAD_UP,
        1 => BTN_DPAD_UP | BTN_DPAD_RIGHT,
        2 => BTN_DPAD_RIGHT,
        3 => BTN_DPAD_DOWN | BTN_DPAD_RIGHT,
        4 => BTN_DPAD_DOWN,
        5 => BTN_DPAD_DOWN | BTN_DPAD_LEFT,
        6 => BTN_DPAD_LEFT,
        7 => BTN_DPAD_UP | BTN_DPAD_LEFT,
        _ => 0,
    }
}

pub(crate) fn map_hid_buttons(profile: HidControllerProfile, pressed_usages: &[u16]) -> u16 {
    let mut mask = 0u16;
    for &usage in pressed_usages {
        let bit = match profile {
            HidControllerProfile::SonyPlayStation => match usage {
                1 => BTN_WEST,         // Square
                2 => BTN_SOUTH,        // Cross
                3 => BTN_EAST,         // Circle
                4 => BTN_NORTH,        // Triangle
                5 => BTN_LEFT_BUMPER,  // L1
                6 => BTN_RIGHT_BUMPER, // R1
                9 => BTN_SELECT,       // Share / Create
                10 => BTN_START,       // Options
                11 => BTN_LEFT_THUMB,  // L3
                12 => BTN_RIGHT_THUMB, // R3
                _ => 0,
            },
            HidControllerProfile::NintendoSwitchPro => match usage {
                1 => BTN_SOUTH,        // B (bottom)
                2 => BTN_EAST,         // A (right)
                3 => BTN_WEST,         // Y (left)
                4 => BTN_NORTH,        // X (top)
                5 => BTN_LEFT_BUMPER,  // L
                6 => BTN_RIGHT_BUMPER, // R
                9 => BTN_SELECT,       // Minus
                10 => BTN_START,       // Plus
                11 => BTN_LEFT_THUMB,  // LStick
                12 => BTN_RIGHT_THUMB, // RStick
                _ => 0,
            },
            HidControllerProfile::Generic => match usage {
                1 => BTN_SOUTH,
                2 => BTN_EAST,
                3 => BTN_WEST,
                4 => BTN_NORTH,
                5 => BTN_LEFT_BUMPER,
                6 => BTN_RIGHT_BUMPER,
                7 => BTN_SELECT,
                8 => BTN_START,
                9 => BTN_LEFT_THUMB,
                10 => BTN_RIGHT_THUMB,
                _ => 0,
            },
        };
        mask |= bit;
    }
    mask
}

fn apply_hid_axis(
    profile: HidControllerProfile,
    usage: u16,
    raw: i32,
    min: i32,
    max: i32,
    axes: &mut [f32; 6],
) {
    match profile {
        HidControllerProfile::SonyPlayStation => match usage {
            HID_USAGE_X => {
                axes[GamepadAxis::LeftStickX as usize] =
                    normalize_hid_range_signed(raw, min, max, false);
            }
            HID_USAGE_Y => {
                axes[GamepadAxis::LeftStickY as usize] =
                    normalize_hid_range_signed(raw, min, max, true);
            }
            HID_USAGE_Z => {
                axes[GamepadAxis::RightStickX as usize] =
                    normalize_hid_range_signed(raw, min, max, false);
            }
            HID_USAGE_RZ => {
                axes[GamepadAxis::RightStickY as usize] =
                    normalize_hid_range_signed(raw, min, max, true);
            }
            HID_USAGE_RX => {
                axes[GamepadAxis::LeftTrigger as usize] =
                    normalize_hid_range_unsigned(raw, min, max);
            }
            HID_USAGE_RY => {
                axes[GamepadAxis::RightTrigger as usize] =
                    normalize_hid_range_unsigned(raw, min, max);
            }
            _ => {}
        },
        HidControllerProfile::NintendoSwitchPro | HidControllerProfile::Generic => match usage {
            HID_USAGE_X => {
                axes[GamepadAxis::LeftStickX as usize] =
                    normalize_hid_range_signed(raw, min, max, false);
            }
            HID_USAGE_Y => {
                axes[GamepadAxis::LeftStickY as usize] =
                    normalize_hid_range_signed(raw, min, max, true);
            }
            HID_USAGE_Z => {
                axes[GamepadAxis::RightStickX as usize] =
                    normalize_hid_range_signed(raw, min, max, false);
            }
            HID_USAGE_RZ => {
                axes[GamepadAxis::RightStickY as usize] =
                    normalize_hid_range_signed(raw, min, max, true);
            }
            HID_USAGE_RX => {
                axes[GamepadAxis::LeftTrigger as usize] =
                    normalize_hid_range_unsigned(raw, min, max);
            }
            HID_USAGE_RY => {
                axes[GamepadAxis::RightTrigger as usize] =
                    normalize_hid_range_unsigned(raw, min, max);
            }
            _ => {}
        },
    }
}

fn diff_hid_state(
    gamepad_id: u32,
    last_buttons: &mut u16,
    last_axes: &mut [f32; 6],
    new_buttons: u16,
    new_axes: [f32; 6],
    out_events: &mut Vec<InputEvent>,
) {
    let changed = *last_buttons ^ new_buttons;
    if changed != 0 {
        for &(mask, button) in &BUTTON_MASK_MAP {
            if (changed & mask) != 0 {
                out_events.push(InputEvent::GamepadButton {
                    gamepad_id,
                    button,
                    pressed: (new_buttons & mask) != 0,
                });
            }
        }
        *last_buttons = new_buttons;
    }

    for (i, &axis) in GAMEPAD_AXES.iter().enumerate() {
        let value = new_axes[i];
        if (value - last_axes[i]).abs() > AXIS_EPSILON {
            last_axes[i] = value;
            out_events.push(InputEvent::GamepadAxis {
                gamepad_id,
                axis,
                value,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_xinput_ig_device_paths() {
        assert!(is_xinput_device_path(
            r"\\?\HID#VID_045E&PID_02FF&IG_00#7&12345"
        ));
        assert!(is_xinput_device_path(r"\\?\HID#VID_045E&ig_01#0"));
        assert!(!is_xinput_device_path(
            r"\\?\HID#VID_054C&PID_0CE6#8&abcdef"
        ));
    }

    #[test]
    fn maps_sony_dualsense_and_switch_pro_buttons_and_hat() {
        assert_eq!(
            HidControllerProfile::from_vid_pid(VID_SONY, 0x0CE6),
            HidControllerProfile::SonyPlayStation
        );
        // DualSense: Cross (2) = South, Circle (3) = East, Options (10) = Start
        let mask = map_hid_buttons(HidControllerProfile::SonyPlayStation, &[2, 3, 10]);
        assert_eq!(mask, BTN_SOUTH | BTN_EAST | BTN_START);

        // Hat switch: 1 = Up-Right, 8 = centered
        assert_eq!(hat_switch_to_dpad_mask(1), BTN_DPAD_UP | BTN_DPAD_RIGHT);
        assert_eq!(hat_switch_to_dpad_mask(8), 0);
    }

    #[test]
    fn normalizes_hid_signed_and_unsigned_axis_ranges() {
        // 8-bit unsigned stick [0, 255] with Y inverted: 0 -> +1.0, 255 -> -1.0
        assert_eq!(normalize_hid_range_signed(0, 0, 255, true), 1.0);
        assert_eq!(normalize_hid_range_signed(255, 0, 255, true), -1.0);
        assert_eq!(normalize_hid_range_unsigned(0, 0, 255), 0.0);
        assert_eq!(normalize_hid_range_unsigned(255, 0, 255), 1.0);
        // Sign extension for 8-bit signed HID value (-1 = 0xFF)
        assert_eq!(decode_hid_value(0xFF, -128, 8), -1);
    }
}
