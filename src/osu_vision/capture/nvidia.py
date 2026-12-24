"""Read NVIDIA driver settings for the lab client without changing them.

NVAPI IDs and layouts come from NVIDIA/nvapi's public headers. This diagnostic
does not load SetSetting, SaveSettings, or any profile mutation function.
"""

import ctypes as ct

U32 = ct.c_uint32
HANDLE = ct.c_void_p
UNICODE_STRING = ct.c_wchar * 2048


class SettingValue(ct.Union):
    _pack_ = 4
    _fields_ = [("dword", U32), ("raw", ct.c_ubyte * 4100)]


class Setting(ct.Structure):
    _pack_ = 4
    _fields_ = [
        ("version", U32),
        ("name", UNICODE_STRING),
        ("id", U32),
        ("type", U32),
        ("location", U32),
        ("current_predefined", U32),
        ("predefined_valid", U32),
        ("predefined", SettingValue),
        ("current", SettingValue),
    ]


class Application(ct.Structure):
    _fields_ = [
        ("version", U32),
        ("predefined", U32),
        ("name", UNICODE_STRING),
        ("friendly_name", UNICODE_STRING),
        ("launcher", UNICODE_STRING),
    ]


SETTINGS = {
    "frame_rate_limit": 0x10835002,
    "background_frame_rate_limit": 0x10835016,
    "vertical_sync": 0x00A879CF,
    "preferred_refresh_rate": 0x0064B541,
    "power_management": 0x1057EB71,
    "prerender_limit": 0x007BA09E,
    "opengl_max_frames_allowed": 0x208E55E3,
    "vrr_mode": 0x1194F158,
    "vrr_app_override": 0x10A879CF,
}


def require_ok(status, operation):
    if status != 0:
        raise RuntimeError(f"{operation}: NVAPI status {status}")


class DriverSettings:
    """The NVAPI read functions, resolved by their public identifiers."""

    def __init__(self):
        library = ct.WinDLL("nvapi64.dll")
        self._query = library.nvapi_QueryInterface
        self._query.argtypes = [U32]
        self._query.restype = HANDLE
        self.initialize = self._function(0x0150E828)
        self.create = self._function(0x0694D52E, ct.POINTER(HANDLE))
        self.destroy = self._function(0xDAD9CFF8, HANDLE)
        self.load = self._function(0x375DBD6B, HANDLE)
        self.base = self._function(0xDA8466A0, HANDLE, ct.POINTER(HANDLE))
        self.find = self._function(
            0xEEE566B2,
            HANDLE,
            ct.c_wchar_p,
            ct.POINTER(HANDLE),
            ct.POINTER(Application),
        )
        self.get = self._function(
            0x73BF8338, HANDLE, HANDLE, U32, ct.POINTER(Setting)
        )

    def _function(self, identifier, *argtypes):
        address = self._query(identifier)
        if not address:
            raise RuntimeError(f"Unavailable NVAPI interface: {identifier:#x}")
        return ct.CFUNCTYPE(ct.c_int32, *argtypes)(address)


def read_setting(driver, session, profile, setting_id) -> dict:
    setting = Setting()
    setting.version = ct.sizeof(Setting) | (1 << 16)
    status = driver.get(session, profile, setting_id, ct.byref(setting))
    row = {"id": hex(setting_id), "status": status}
    if status != 0:
        return row
    row.update(
        name=setting.name,
        type=setting.type,
        location=setting.location,
        current_predefined=bool(setting.current_predefined),
    )
    if setting.type == 0:
        value = setting.current.dword
        row.update(value=value, value_hex=hex(value))
    return row


def inspect(application_name: str) -> dict:
    """Return the base and per-application values of SETTINGS."""
    driver = DriverSettings()
    require_ok(driver.initialize(), "Initialize")
    session = HANDLE()
    require_ok(driver.create(ct.byref(session)), "CreateSession")
    try:
        require_ok(driver.load(session), "LoadSettings")
        base = HANDLE()
        require_ok(driver.base(session, ct.byref(base)), "GetBaseProfile")
        application = Application()
        application.version = ct.sizeof(Application) | (1 << 16)
        profile = HANDLE()
        status = driver.find(
            session, application_name, ct.byref(profile), application
        )
        profiles = {"base": base}
        if status == 0:
            profiles["application"] = profile
        return {
            "application_query": application_name,
            "application_find_status": status,
            "matched_application": application.name if status == 0 else None,
            "profiles": {
                label: {
                    name: read_setting(driver, session, handle, setting_id)
                    for name, setting_id in SETTINGS.items()
                }
                for label, handle in profiles.items()
            },
        }
    finally:
        require_ok(driver.destroy(session), "DestroySession")
