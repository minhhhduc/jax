use proc_macro::TokenStream;
use proc_macro_crate::{FoundCrate, crate_name};
use quote::quote;
use syn::{Item, parse_macro_input};

fn jax_crate_path() -> proc_macro2::TokenStream {
    match crate_name("rust-jax") {
        Ok(FoundCrate::Itself) => quote!(::jax),
        Ok(FoundCrate::Name(name)) => {
            let name = syn::Ident::new(&name, proc_macro2::Span::call_site());
            quote!(::#name)
        }
        Err(_) => quote!(::jax),
    }
}

/// Registers a Rust type as one source-level custom decorator family.
///
/// The registration key is derived from the declaration's source span rather
/// than its display name. The same generic declaration therefore contributes
/// one family key for all monomorphizations, while same-named declarations in
/// different modules/files remain distinct. Repeated applications are safe:
/// they submit duplicate descriptors that the runtime registry deduplicates.
#[proc_macro_attribute]
pub fn register_custom_decorator_type(attr: TokenStream, item: TokenStream) -> TokenStream {
    if !attr.is_empty() {
        return syn::Error::new(
            proc_macro2::Span::call_site(),
            "register_custom_decorator_type does not accept arguments",
        )
        .into_compile_error()
        .into();
    }
    let item = parse_macro_input!(item as Item);
    let root = jax_crate_path();

    let ident = match &item {
        Item::Struct(item) => &item.ident,
        Item::Enum(item) => &item.ident,
        Item::Union(item) => &item.ident,
        _ => {
            return syn::Error::new_spanned(
                item,
                "register_custom_decorator_type requires a struct, enum, or union",
            )
            .into_compile_error()
            .into();
        }
    };
    let name = ident.to_string();
    let source_span = ident.span().unwrap();
    let identity = format!(
        "{}:{}:{}",
        source_span.file(),
        source_span.line(),
        source_span.column()
    );

    quote! {
        #item

        #root::inventory::submit! {
            #root::_src::custom_api_util::CustomDecoratorTypeDescriptor::new(#name, #identity)
        }
    }
    .into()
}
