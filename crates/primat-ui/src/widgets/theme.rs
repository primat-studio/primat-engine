use primat_render2d::Color;

/// Dark graphite UI visual palette.
#[derive(Debug, Clone, Copy)]
pub struct UiTheme {
    pub bg_canvas: Color,
    pub bg_panel: Color,
    pub bg_surface: Color,
    pub bg_surface_hover: Color,
    pub bg_surface_active: Color,
    pub border_subtle: Color,
    pub border_focus: Color,
    pub accent: Color,
    pub accent_soft: Color,
    pub text_primary: Color,
    pub text_muted: Color,
    pub danger: Color,
    pub override_dot: Color,
}

impl Default for UiTheme {
    fn default() -> Self {
        Self {
            bg_canvas: Color::from_rgba8(11, 12, 16, 255),
            bg_panel: Color::from_rgba8(18, 20, 26, 248),
            bg_surface: Color::from_rgba8(28, 31, 40, 255),
            bg_surface_hover: Color::from_rgba8(38, 43, 55, 255),
            bg_surface_active: Color::from_rgba8(52, 82, 138, 255),
            border_subtle: Color::from_rgba8(48, 53, 66, 255),
            border_focus: Color::from_rgba8(116, 174, 255, 255),
            accent: Color::from_rgba8(96, 156, 255, 255),
            accent_soft: Color::from_rgba8(64, 114, 204, 110),
            text_primary: Color::from_rgba8(232, 236, 244, 255),
            text_muted: Color::from_rgba8(146, 154, 170, 255),
            danger: Color::from_rgba8(228, 86, 86, 255),
            override_dot: Color::from_rgba8(242, 184, 75, 255),
        }
    }
}
