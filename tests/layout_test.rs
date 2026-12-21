use jax::_src::layout::{
    AUTO_LAYOUT, Format, Layout, LayoutMode, get_layout_mode, use_layout_mode,
};

#[test]
fn layout_order_and_mode_scoping() {
    assert_eq!(AUTO_LAYOUT.to_string(), "AutoLayout");
    assert_eq!(get_layout_mode(), LayoutMode::Auto);
    use_layout_mode(LayoutMode::Jax, || {
        assert_eq!(get_layout_mode(), LayoutMode::Jax);
        use_layout_mode(LayoutMode::PallasTpu, || {
            assert_eq!(get_layout_mode(), LayoutMode::PallasTpu);
        });
        assert_eq!(get_layout_mode(), LayoutMode::Jax);
    });
    assert_eq!(get_layout_mode(), LayoutMode::Auto);

    let layout = Layout::from_minor_to_major(&[1, 0], Some(vec![vec![8, 128]]), 0);
    assert_eq!(layout.major_to_minor, vec![0, 1]);
    assert_eq!(layout.minor_to_major(), vec![1, 0]);
    assert_eq!(Layout::row_major(3).major_to_minor, vec![0, 1, 2]);
    assert_eq!(
        layout
            .update(Some(vec![1, 0]), None, Some(4))
            .sub_byte_element_size_in_bits,
        4
    );
    assert!(layout.check_compatible_aval(&[2]).is_err());

    let fmt = Format::new(Some(layout), Some("replicated"));
    assert_eq!(fmt.sharding, Some("replicated"));
}
