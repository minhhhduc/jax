use proc_macro::TokenStream;
use proc_macro_crate::{FoundCrate, crate_name};
use quote::{format_ident, quote};
use syn::{ImplItemFn, Item, ReceiverKind, ReturnType, Safety, Type, parse_macro_input};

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

/// Attach typed, read-only source property metadata to an inherent method.
///
/// The method is emitted unchanged.  The generated associated constructor
/// stores the original method item itself in a typed descriptor; it does not
/// create a wrapper or execute the getter. The generated function-pointer
/// type keeps aliases, borrowed returns, and explicit receiver lifetimes in
/// the compiler-checked getter representation.
#[proc_macro_attribute]
pub fn property(attr: TokenStream, item: TokenStream) -> TokenStream {
    if !attr.is_empty() {
        return syn::Error::new(
            proc_macro2::Span::call_site(),
            "property does not accept arguments",
        )
        .into_compile_error()
        .into();
    }

    let item = parse_macro_input!(item as ImplItemFn);
    let root = jax_crate_path();
    let ident = item.sig.ident.clone();

    let Some(receiver) = item.sig.receiver() else {
        return syn::Error::new_spanned(
            &item.sig,
            "property requires an inherent method with a shared receiver",
        )
        .into_compile_error()
        .into();
    };
    if !matches!(
        &receiver.kind,
        ReceiverKind::Reference(_, _, mutability) if mutability.is_none()
    ) {
        return syn::Error::new_spanned(
            receiver,
            "property requires a shared `&self` or `&'a self` receiver",
        )
        .into_compile_error()
        .into();
    }
    if item.sig.inputs.len() != 1 {
        return syn::Error::new_spanned(
            &item.sig.inputs,
            "property getter cannot have arguments after its receiver",
        )
        .into_compile_error()
        .into();
    }

    if item.sig.asyncness.is_some()
        || !matches!(item.sig.safety, Safety::Default)
        || item.sig.abi.is_some()
    {
        return syn::Error::new_spanned(
            &item.sig,
            "property getters must use an ordinary safe Rust method ABI",
        )
        .into_compile_error()
        .into();
    }

    // A generic function item with type/const parameters cannot be stored as
    // one concrete descriptor value. Generic impl parameters and method
    // lifetime parameters remain fully supported by the inferred item type.
    if item.sig.generics.params.iter().any(|parameter| {
        matches!(
            parameter,
            syn::GenericParam::Type(_) | syn::GenericParam::Const(_)
        )
    }) {
        return syn::Error::new_spanned(
            &item.sig.generics,
            "property getters may use lifetime parameters, but not method type or const parameters",
        )
        .into_compile_error()
        .into();
    }

    let receiver_type = match &receiver.kind {
        ReceiverKind::Reference(_, lifetime, _) => match lifetime {
            Some(lifetime) => quote!(&#lifetime Self),
            None => quote!(&Self),
        },
        _ => unreachable!("shared receiver validated above"),
    };
    let mut descriptor_generics = item.sig.generics.clone();
    let descriptor_where_clause = descriptor_generics.where_clause.take();
    let return_tokens = match &item.sig.output {
        ReturnType::Default => quote!(),
        ReturnType::Type(_, ty) => {
            if matches!(ty.as_ref(), Type::ImplTrait(_)) {
                return syn::Error::new_spanned(
                    ty,
                    "property getters with `impl Trait` returns need a typed adapter",
                )
                .into_compile_error()
                .into();
            }
            quote!(-> #ty)
        }
    };
    let getter_type = quote!(fn(#receiver_type) #return_tokens);

    let source_span = ident.span().unwrap();
    let declaration = format!(
        "{}:{}:{}",
        source_span.file(),
        source_span.line(),
        source_span.column()
    );
    let name = ident.to_string();
    let descriptor_fn = format_ident!("__jax_property_{}", ident);
    let visibility = &item.vis;
    // Conditional attributes control whether the original method exists at
    // all.  Carry only those attributes to the generated constructor: copying
    // every method attribute would duplicate unrelated metadata such as
    // `inline`, `doc`, or `deprecated` on a synthetic item.
    let conditional_attributes = item.attrs.iter().filter(|attribute| {
        attribute.path().is_ident("cfg") || attribute.path().is_ident("cfg_attr")
    });

    quote! {
        #item

        #(#conditional_attributes)*
        #[doc(hidden)]
        #visibility fn #descriptor_fn #descriptor_generics(
        ) -> #root::_src::util::PropertyDescriptor<Self, #getter_type>
        #descriptor_where_clause {
            #root::_src::util::PropertyDescriptor::read_only(
                #declaration,
                #name,
                Self::#ident,
            )
        }
    }
    .into()
}
