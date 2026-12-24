use proc_macro::TokenStream;
use proc_macro_crate::{FoundCrate, crate_name};
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream, Parser};
use syn::punctuated::Punctuated;
use syn::{
    Expr, ExprLit, Fields, Ident, ImplItemFn, Item, ItemStruct, Lit, Meta, ReceiverKind,
    ReturnType, Safety, Token, Type, parse_macro_input,
};

fn jax_crate_path() -> proc_macro2::TokenStream {
    match crate_name("rust-jax") {
        Ok(FoundCrate::Itself) => quote!(::jax),
        Ok(FoundCrate::Name(name)) if name == "rust_jax" => quote!(::jax),
        Ok(FoundCrate::Name(name)) => {
            let name = syn::Ident::new(&name, proc_macro2::Span::call_site());
            quote!(::#name)
        }
        Err(_) => quote!(::jax),
    }
}

fn has_explicit_derive(attrs: &[syn::Attribute], trait_name: &str) -> bool {
    attrs
        .iter()
        .filter(|attribute| attribute.path().is_ident("derive"))
        .filter_map(|attribute| {
            let Meta::List(list) = &attribute.meta else {
                return None;
            };
            Punctuated::<syn::Path, Token![,]>::parse_terminated
                .parse2(list.tokens.clone())
                .ok()
        })
        .flatten()
        .any(|path| {
            path.segments
                .last()
                .is_some_and(|segment| segment.ident == trait_name)
        })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InitMode {
    Generated,
    Preserve,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EqMode {
    Derive,
    Preserve,
    None,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HashMode {
    Preserve,
    None,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ReprMode {
    SourceBool,
    RustDebug,
    Preserve,
    None,
}

struct DataclassOptions {
    frozen: bool,
    _slots: bool,
    init: InitMode,
    eq: EqMode,
    hash: HashMode,
    repr: ReprMode,
}

impl Default for DataclassOptions {
    fn default() -> Self {
        Self {
            frozen: false,
            _slots: false,
            init: InitMode::Generated,
            eq: EqMode::Derive,
            hash: HashMode::None,
            repr: ReprMode::None,
        }
    }
}

impl Parse for DataclassOptions {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut options = Self::default();
        let mut seen = Vec::<String>::new();
        while !input.is_empty() {
            let name: Ident = input.parse()?;
            let option_name = name.to_string();
            if seen.iter().any(|previous| previous == &option_name) {
                return Err(syn::Error::new_spanned(name, "duplicate dataclass option"));
            }
            seen.push(option_name.clone());
            if input.peek(Token![=]) {
                input.parse::<Token![=]>()?;
                let value: Ident = input.parse()?;
                match option_name.as_str() {
                    "init" => {
                        options.init = match value.to_string().as_str() {
                            "generated" => InitMode::Generated,
                            "preserve" => InitMode::Preserve,
                            _ => {
                                return Err(syn::Error::new_spanned(
                                    value,
                                    "dataclass init must be `generated` or `preserve`",
                                ));
                            }
                        };
                    }
                    "eq" => {
                        options.eq = match value.to_string().as_str() {
                            "derive" => EqMode::Derive,
                            "preserve" => EqMode::Preserve,
                            "none" => EqMode::None,
                            _ => {
                                return Err(syn::Error::new_spanned(
                                    value,
                                    "dataclass eq must be `derive`, `preserve`, or `none`",
                                ));
                            }
                        };
                    }
                    "hash" => match value.to_string().as_str() {
                        "preserve" => options.hash = HashMode::Preserve,
                        "none" => options.hash = HashMode::None,
                        "derive" => {
                            return Err(syn::Error::new_spanned(
                                value,
                                "dataclass hash derive requires a source-proven hash adapter; use `hash = preserve` or `none` in this slice",
                            ));
                        }
                        _ => {
                            return Err(syn::Error::new_spanned(
                                value,
                                "dataclass hash must be `preserve` or `none`",
                            ));
                        }
                    },
                    "repr" => {
                        options.repr = match value.to_string().as_str() {
                            "source_bool" => ReprMode::SourceBool,
                            "rust_debug" => ReprMode::RustDebug,
                            "preserve" => ReprMode::Preserve,
                            "none" => ReprMode::None,
                            _ => {
                                return Err(syn::Error::new_spanned(
                                    value,
                                    "dataclass repr must be `source_bool`, `rust_debug`, `preserve`, or `none`",
                                ));
                            }
                        };
                    }
                    "order" => {
                        if value != "preserve" {
                            return Err(syn::Error::new_spanned(
                                value,
                                "dataclass order generation is not in this bounded slice; use `order = preserve`",
                            ));
                        }
                    }
                    _ => {
                        return Err(syn::Error::new_spanned(name, "unknown dataclass option"));
                    }
                }
            } else {
                match option_name.as_str() {
                    "frozen" => options.frozen = true,
                    "slots" => options._slots = true,
                    _ => {
                        return Err(syn::Error::new_spanned(name, "unknown dataclass option"));
                    }
                }
            }
            if input.peek(Token![,]) {
                input.parse::<Token![,]>()?;
            }
        }
        Ok(options)
    }
}

enum FieldDefault {
    Bool(bool),
    Factory(syn::Path),
}

struct FieldInfo {
    ident: Ident,
    ty: Type,
    default: Option<FieldDefault>,
    init: bool,
    static_: bool,
}
fn parse_field_attributes(
    field: &mut syn::Field,
) -> syn::Result<(Option<FieldDefault>, bool, bool)> {
    let mut retained = Vec::new();
    let mut default = None;
    let mut init = true;
    let mut static_ = false;
    for attribute in field.attrs.drain(..) {
        if !attribute.path().is_ident("dataclass") {
            retained.push(attribute);
            continue;
        }
        let Meta::List(list) = &attribute.meta else {
            return Err(syn::Error::new_spanned(
                attribute,
                "dataclass field options require a list",
            ));
        };
        let options =
            Punctuated::<Meta, Token![,]>::parse_terminated.parse2(list.tokens.clone())?;
        for option in options {
            match option {
                Meta::Path(path) if path.is_ident("static_field") => static_ = true,
                Meta::NameValue(name_value) if name_value.path.is_ident("init") => {
                    let Expr::Lit(ExprLit {
                        lit: Lit::Bool(ref value),
                        ..
                    }) = name_value.value
                    else {
                        return Err(syn::Error::new_spanned(
                            name_value,
                            "dataclass field init must be a boolean",
                        ));
                    };
                    init = value.value;
                }
                Meta::NameValue(name_value) if name_value.path.is_ident("default") => {
                    let Expr::Lit(ExprLit {
                        lit: Lit::Bool(ref value),
                        ..
                    }) = name_value.value
                    else {
                        return Err(syn::Error::new_spanned(
                            name_value,
                            "this bounded dataclass slice accepts only boolean immutable defaults",
                        ));
                    };
                    if default.is_some() {
                        return Err(syn::Error::new_spanned(
                            name_value,
                            "dataclass field has more than one default",
                        ));
                    }
                    default = Some(FieldDefault::Bool(value.value));
                }
                Meta::NameValue(name_value) if name_value.path.is_ident("default_factory") => {
                    let Expr::Path(ref path) = name_value.value else {
                        return Err(syn::Error::new_spanned(
                            name_value,
                            "default_factory must be a function path",
                        ));
                    };
                    if default.is_some() {
                        return Err(syn::Error::new_spanned(
                            name_value,
                            "dataclass field has more than one default",
                        ));
                    }
                    default = Some(FieldDefault::Factory(path.path.clone()));
                }
                other => {
                    return Err(syn::Error::new_spanned(
                        other,
                        "unknown dataclass field option; use `static_field`, `init = bool`, `default = bool`, or `default_factory = path`",
                    ));
                }
            }
        }
    }
    field.attrs = retained;
    Ok((default, init, static_))
}
#[proc_macro_attribute]
pub fn dataclass(attr: TokenStream, item: TokenStream) -> TokenStream {
    let options = parse_macro_input!(attr as DataclassOptions);
    let mut item = parse_macro_input!(item as ItemStruct);
    let Fields::Named(fields) = &mut item.fields else {
        return syn::Error::new_spanned(
            &item,
            "dataclass requires a named-field struct in this bounded slice",
        )
        .into_compile_error()
        .into();
    };

    if options.frozen
        && fields
            .named
            .iter()
            .any(|field| !matches!(field.vis, syn::Visibility::Inherited))
    {
        return syn::Error::new_spanned(
            &item,
            "dataclass frozen fields must be private; public mutable fields are not source-faithful",
        )
        .into_compile_error()
        .into();
    }

    if options.eq == EqMode::Derive
        && (has_explicit_derive(&item.attrs, "PartialEq") || has_explicit_derive(&item.attrs, "Eq"))
    {
        return syn::Error::new_spanned(
            &item,
            "dataclass eq = derive conflicts with explicit PartialEq/Eq derive; use `eq = preserve`",
        )
        .into_compile_error()
        .into();
    }
    if matches!(options.repr, ReprMode::SourceBool | ReprMode::RustDebug)
        && has_explicit_derive(&item.attrs, "Debug")
    {
        return syn::Error::new_spanned(
            &item,
            "dataclass repr generation conflicts with explicit Debug derive; use `repr = preserve`",
        )
        .into_compile_error()
        .into();
    }

    let mut infos = Vec::new();
    for field in fields.named.iter_mut() {
        let Some(ident) = field.ident.clone() else {
            return syn::Error::new_spanned(field, "dataclass fields need names")
                .into_compile_error()
                .into();
        };
        let (default, init, static_) = match parse_field_attributes(field) {
            Ok(values) => values,
            Err(error) => return error.into_compile_error().into(),
        };
        infos.push(FieldInfo {
            ident,
            ty: field.ty.clone(),
            default,
            init,
            static_,
        });
    }
    let mut saw_default = false;
    for field in infos.iter().filter(|field| field.init) {
        if field.default.is_some() {
            saw_default = true;
        } else if saw_default {
            return syn::Error::new_spanned(
                &field.ident,
                "dataclass required fields cannot follow defaulted fields",
            )
            .into_compile_error()
            .into();
        }
    }

    if options.init == InitMode::Generated
        && infos.iter().all(|field| field.default.is_some())
        && has_explicit_derive(&item.attrs, "Default")
    {
        return syn::Error::new_spanned(
            &item,
            "dataclass generated Default conflicts with explicit Default derive; remove the derive or use `init = preserve`",
        )
        .into_compile_error()
        .into();
    }

    if options.hash == HashMode::Preserve && options.eq == EqMode::None {
        return syn::Error::new_spanned(
            &item,
            "dataclass hash preservation requires an equality contract",
        )
        .into_compile_error()
        .into();
    }
    if options.repr == ReprMode::SourceBool
        && infos
            .iter()
            .any(|field| !matches!(field.ty, Type::Path(ref path) if path.path.is_ident("bool")))
    {
        return syn::Error::new_spanned(&item, "dataclass source_bool repr requires bool fields")
            .into_compile_error()
            .into();
    }

    let ident = item.ident.clone();
    let (impl_generics, type_generics, where_clause) = item.generics.split_for_impl();
    let root = jax_crate_path();
    let descriptor_fields = infos.iter().map(|field| {
        let name = field.ident.to_string();
        let init = field.init;
        let static_ = field.static_;
        quote!(#root::_src::tree_util::RustTreeDataclassField::new(#name, #init, #static_))
    });
    let descriptor = quote! {
        impl #impl_generics #ident #type_generics #where_clause {
            #[doc(hidden)]
            pub const __RUSTTREE_DATACLASS_FIELDS: &'static [#root::_src::tree_util::RustTreeDataclassField] = &[
                #(#descriptor_fields),*
            ];
        }
    };
    let metadata_registration = if item.generics.params.is_empty() {
        let type_id_fn = format_ident!("__jax_dataclass_type_id_{}", ident);
        let fields_fn = format_ident!("__jax_dataclass_fields_{}", ident);
        quote! {
            #[doc(hidden)]
            #[allow(non_snake_case)]
            fn #type_id_fn() -> ::core::any::TypeId {
                ::core::any::TypeId::of::<#ident>()
            }
            #[doc(hidden)]
            #[allow(non_snake_case)]
            fn #fields_fn() -> &'static [#root::_src::tree_util::RustTreeDataclassField] {
                #ident::__RUSTTREE_DATACLASS_FIELDS
            }
            #root::inventory::submit! {
                #root::_src::tree_util::RustTreeDataclassMetadataRegistration::new(
                    #type_id_fn,
                    #fields_fn,
                )
            }
        }
    } else {
        quote! {}
    };
    if options.init == InitMode::Generated
        && let Some(field) = infos
            .iter()
            .find(|field| !field.init && field.default.is_none())
    {
        return syn::Error::new_spanned(
            &field.ident,
            "dataclass init = generated cannot initialize an init = false field without a default; use init = preserve or provide a default",
        )
        .into_compile_error()
        .into();
    }
    let generated = if options.init == InitMode::Generated {
        let required = infos
            .iter()
            .filter(|field| field.init && field.default.is_none())
            .map(|field| {
                let name = &field.ident;
                let ty = &field.ty;
                quote!(#name: #ty)
            });
        let assignments = infos.iter().map(|field| {
            let name = &field.ident;
            match &field.default {
                None => quote!(#name),
                Some(FieldDefault::Bool(value)) => quote!(#name: #value),
                Some(FieldDefault::Factory(path)) => quote!(#name: #path()),
            }
        });
        let all_args = infos.iter().map(|field| {
            let name = &field.ident;
            let ty = &field.ty;
            quote!(#name: #ty)
        });
        let all_assignments = infos.iter().map(|field| {
            let name = &field.ident;
            quote!(#name)
        });
        let default_impl = if infos.iter().all(|field| field.default.is_some()) {
            quote! {
                impl #impl_generics ::core::default::Default for #ident #type_generics #where_clause {
                    fn default() -> Self { Self::new() }
                }
            }
        } else {
            quote!()
        };
        quote! {
            impl #impl_generics #ident #type_generics #where_clause {
                pub fn new(#(#required),*) -> Self {
                    Self { #(#assignments),* }
                }
                pub fn with_all(#(#all_args),*) -> Self {
                    Self { #(#all_assignments),* }
                }
            }
            #default_impl
        }
    } else {
        quote!()
    };

    let equality = if options.eq == EqMode::Derive {
        let fields = infos.iter().map(|field| {
            let name = &field.ident;
            quote!(self.#name == other.#name)
        });
        let mut partial_eq_generics = item.generics.clone();
        for field in &infos {
            let ty = &field.ty;
            partial_eq_generics
                .make_where_clause()
                .predicates
                .push(syn::parse_quote!(#ty: ::core::cmp::PartialEq));
        }
        let (partial_eq_impl_generics, partial_eq_type_generics, partial_eq_where_clause) =
            partial_eq_generics.split_for_impl();
        let mut eq_generics = item.generics.clone();
        for field in &infos {
            let ty = &field.ty;
            eq_generics
                .make_where_clause()
                .predicates
                .push(syn::parse_quote!(#ty: ::core::cmp::Eq));
        }
        let (eq_impl_generics, eq_type_generics, eq_where_clause) = eq_generics.split_for_impl();
        quote! {
            impl #partial_eq_impl_generics ::core::cmp::PartialEq for #ident #partial_eq_type_generics #partial_eq_where_clause {
                fn eq(&self, other: &Self) -> bool { true #(&& #fields)* }
            }
            impl #eq_impl_generics ::core::cmp::Eq for #ident #eq_type_generics #eq_where_clause {}
        }
    } else {
        quote!()
    };

    let repr = match options.repr {
        ReprMode::SourceBool => {
            let fields = infos.iter().map(|field| {
                let name = &field.ident;
                let label = name.to_string();
                quote! {
                    result.push_str(#label);
                    result.push('=');
                    result.push_str(if self.#name { "True" } else { "False" });
                    result.push_str(", ");
                }
            });
            quote! {
                impl #impl_generics #ident #type_generics #where_clause {
                    pub fn source_repr(&self) -> String {
                        let mut result = concat!(stringify!(#ident), "(").to_owned();
                        #(#fields)*
                        if result.ends_with(", ") { result.truncate(result.len() - 2); }
                        result.push(')');
                        result
                    }
                }
                impl #impl_generics ::core::fmt::Debug for #ident #type_generics #where_clause {
                    fn fmt(&self, formatter: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
                        formatter.write_str(&self.source_repr())
                    }
                }
            }
        }
        ReprMode::RustDebug => {
            let fields = infos.iter().map(|field| {
                let name = &field.ident;
                quote!(.field(stringify!(#name), &self.#name))
            });
            quote! {
                impl #impl_generics ::core::fmt::Debug for #ident #type_generics #where_clause {
                    fn fmt(&self, formatter: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
                        formatter.debug_struct(stringify!(#ident)) #(#fields)* .finish()
                    }
                }
            }
        }
        ReprMode::Preserve | ReprMode::None => quote!(),
    };

    quote! {
        #item
        #generated
        #equality
        #repr
        #descriptor
        #metadata_registration
    }
    .into()
}

/// Preserve the source `jax._src.util.immutable` decorator contract for a
/// Rust class-like struct.
///
/// The declaration remains the same type and its existing constructors,
/// equality, hashing, and representation are untouched.  The generated
/// methods route through the shared runtime helpers so function and
/// attribute forms do not duplicate identity or mutation behavior.
#[proc_macro_attribute]
pub fn immutable(attr: TokenStream, item: TokenStream) -> TokenStream {
    if !attr.is_empty() {
        return syn::Error::new(
            proc_macro2::Span::call_site(),
            "immutable does not accept arguments",
        )
        .into_compile_error()
        .into();
    }

    let item = parse_macro_input!(item as ItemStruct);
    let Fields::Named(fields) = &item.fields else {
        return syn::Error::new_spanned(
            &item,
            "immutable requires a named-field struct in this bounded slice",
        )
        .into_compile_error()
        .into();
    };
    if fields
        .named
        .iter()
        .any(|field| !matches!(field.vis, syn::Visibility::Inherited))
    {
        return syn::Error::new_spanned(
            &item,
            "immutable fields must be private; public mutable fields are not source-faithful",
        )
        .into_compile_error()
        .into();
    }

    // The source-facing crate is exported as `jax` even though the Cargo
    // package is named `rust-jax`; immutable is intentionally usable from an
    // external crate through that documented path.
    let root = quote!(::jax);
    let ident = item.ident.clone();
    let source_span = ident.span().unwrap();
    let declaration = format!(
        "{}:{}:{}",
        source_span.file(),
        source_span.line(),
        source_span.column()
    );
    let (impl_generics, type_generics, where_clause) = item.generics.split_for_impl();
    quote! {
        #item

        impl #impl_generics #ident #type_generics #where_clause {
            #[doc(hidden)]
            pub fn __immutable_class__() -> #root::_src::util::ImmutableClassDescriptor {
                #root::_src::util::immutable(
                    #root::_src::util::immutable_class_descriptor(
                        #root::_src::custom_api_util::ClassToken::source(
                            stringify!(#ident),
                            #declaration,
                        ),
                    ),
                )
            }

            #[doc(hidden)]
            pub fn __deepcopy__<M: ?Sized>(
                value: &::std::sync::Arc<Self>,
                _memo: &M,
            ) -> ::std::sync::Arc<Self> {
                Self::__immutable_class__()
                    .deepcopy(value, _memo)
                    .expect("immutable protocol is installed")
            }

            #[doc(hidden)]
            pub fn __getstate__(&self) -> Option<#root::_src::core::CoreIrValue> {
                Self::__immutable_class__()
                    .getstate(self)
                    .expect("immutable protocol is installed")
            }

            #[doc(hidden)]
            pub fn __setstate__<S>(&self, state: S) {
                Self::__immutable_class__()
                    .setstate(self, state)
                    .expect("immutable protocol is installed");
            }

            #[doc(hidden)]
            pub fn __setattr__<V>(
                &self,
                name: &str,
                _value: V,
            ) -> Result<(), #root::_src::core::SourceError> {
                Self::__immutable_class__().setattr(self, name, _value)
            }

            #[doc(hidden)]
            pub fn __delattr__(
                &self,
                name: &str,
            ) -> Result<(), #root::_src::core::SourceError> {
                Self::__immutable_class__().delattr(self, name)
            }
        }
    }
    .into()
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

fn parse_dataclass_registration_options(
    attr: TokenStream,
) -> syn::Result<
    Option<(
        proc_macro2::TokenStream,
        proc_macro2::TokenStream,
        proc_macro2::TokenStream,
    )>,
> {
    if attr.is_empty() {
        return Ok(None);
    }
    let options = Punctuated::<Meta, Token![,]>::parse_terminated.parse2(attr.into())?;
    let mut data = None;
    let mut meta = None;
    let mut drop = None;
    for option in options {
        let Meta::NameValue(name_value) = option else {
            return Err(syn::Error::new_spanned(
                option,
                "register_dataclass options must be data_fields = [...], meta_fields = [...], or drop_fields = [...]",
            ));
        };
        let slot = if name_value.path.is_ident("data_fields") {
            &mut data
        } else if name_value.path.is_ident("meta_fields") {
            &mut meta
        } else if name_value.path.is_ident("drop_fields") {
            &mut drop
        } else {
            return Err(syn::Error::new_spanned(
                name_value.path,
                "unknown register_dataclass option",
            ));
        };
        if slot.is_some() {
            return Err(syn::Error::new_spanned(
                name_value.path,
                "duplicate register_dataclass option",
            ));
        }
        let Expr::Array(array) = name_value.value else {
            return Err(syn::Error::new_spanned(
                name_value,
                "register_dataclass field options must be string lists",
            ));
        };
        let mut values = Vec::new();
        for value in array.elems {
            let Expr::Lit(ExprLit {
                lit: Lit::Str(value),
                ..
            }) = value
            else {
                return Err(syn::Error::new_spanned(
                    value,
                    "register_dataclass field options must contain only strings",
                ));
            };
            values.push(value);
        }
        *slot = Some(quote! { &[#(#values),*] });
    }
    let data = data.map_or_else(|| quote! { None }, |value| quote! { Some(#value) });
    let meta = meta.map_or_else(|| quote! { None }, |value| quote! { Some(#value) });
    let drop = drop.unwrap_or_else(|| quote! { &[] });
    Ok(Some((data, meta, drop)))
}
fn register_rusttree_class_attribute(
    attr: TokenStream,
    item: TokenStream,
    keyed: bool,
    dataclass: bool,
) -> TokenStream {
    let registration_options = if dataclass {
        match parse_dataclass_registration_options(attr) {
            Ok(value) => value,
            Err(error) => return error.into_compile_error().into(),
        }
    } else {
        if !attr.is_empty() {
            return syn::Error::new(
                proc_macro2::Span::call_site(),
                "rusttree class registration attributes do not accept arguments",
            )
            .into_compile_error()
            .into();
        }
        None
    };
    let item = parse_macro_input!(item as Item);
    let root = jax_crate_path();
    let (ident, generics) = match &item {
        Item::Struct(item) => (&item.ident, &item.generics),
        Item::Enum(item) => (&item.ident, &item.generics),
        Item::Union(item) => (&item.ident, &item.generics),
        _ => {
            return syn::Error::new_spanned(
                item,
                "rusttree class registration requires a struct, enum, or union",
            )
            .into_compile_error()
            .into();
        }
    };
    if !generics.params.is_empty() {
        return syn::Error::new_spanned(
            generics,
            "rusttree class registration attributes require a concrete non-generic type; use the function form for each monomorphization",
        )
        .into_compile_error()
        .into();
    }
    let method = if dataclass {
        format_ident!("__register_dataclass")
    } else if keyed {
        format_ident!("__register_rusttree_with_keys_class")
    } else {
        format_ident!("__register_rusttree_node_class")
    };
    let auto_method = if dataclass {
        format_ident!("__register_dataclass_auto")
    } else if keyed {
        format_ident!("__register_rusttree_with_keys_class_auto")
    } else {
        format_ident!("__register_rusttree_node_class_auto")
    };
    let register = if dataclass {
        match registration_options {
            Some((data, meta, drop)) => quote! {
                #root::_src::tree_util::register_dataclass_with_fields::<Self>(class, #data, #meta, #drop)
            },
            None => quote! { #root::_src::tree_util::register_dataclass::<Self>(class) },
        }
    } else if keyed {
        quote! { #root::_src::tree_util::register_rusttree_with_keys_class::<Self>(class) }
    } else {
        quote! { #root::_src::tree_util::register_rusttree_node_class::<Self>(class) }
    };
    quote! {
        #item

        impl #ident {
            #[doc(hidden)]
            pub fn #method(
                class: #root::_src::custom_api_util::ClassToken,
            ) -> ::std::result::Result<
                #root::_src::custom_api_util::ClassToken,
                #root::_src::core::SourceError,
            > {
                #register
            }

            #[doc(hidden)]
            pub fn #auto_method() -> ::std::result::Result<(), #root::_src::core::SourceError> {
                Self::#method(
                    #root::_src::custom_api_util::ClassToken::native::<Self>(),
                )
                .map(|_| ())
            }
        }

        #root::inventory::submit! {
            #root::_src::tree_util::RustTreeClassRegistration::new(#ident::#auto_method)
        }
    }
    .into()
}
/// Register a typed Rust RustTree class through the shared node registry.
#[proc_macro_attribute]
pub fn register_rusttree_node_class(attr: TokenStream, item: TokenStream) -> TokenStream {
    register_rusttree_class_attribute(attr, item, false, false)
}

/// Register a typed Rust keyed RustTree class through the shared node registry.
#[proc_macro_attribute]
pub fn register_rusttree_with_keys_class(attr: TokenStream, item: TokenStream) -> TokenStream {
    register_rusttree_class_attribute(attr, item, true, false)
}
/// Register a typed Rust dataclass RustTree node through the shared registry.
#[proc_macro_attribute]
pub fn register_dataclass(attr: TokenStream, item: TokenStream) -> TokenStream {
    register_rusttree_class_attribute(attr, item, false, true)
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

    quote! {
        #item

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

// ---------------------------------------------------------------------------
// Public JAX transformation attribute macros (R-10, R-11)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TransformKind {
    Jit,
    Grad,
    ValueAndGrad,
    Vmap,
    Remat,
    Checkpoint,
    CustomJvp,
    CustomVjp,
}

impl TransformKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Jit => "jit",
            Self::Grad => "grad",
            Self::ValueAndGrad => "value_and_grad",
            Self::Vmap => "vmap",
            Self::Remat => "remat",
            Self::Checkpoint => "checkpoint",
            Self::CustomJvp => "custom_jvp",
            Self::CustomVjp => "custom_vjp",
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        match name {
            "jit" => Some(Self::Jit),
            "grad" => Some(Self::Grad),
            "value_and_grad" => Some(Self::ValueAndGrad),
            "vmap" => Some(Self::Vmap),
            "remat" => Some(Self::Remat),
            "checkpoint" => Some(Self::Checkpoint),
            "custom_jvp" => Some(Self::CustomJvp),
            "custom_vjp" => Some(Self::CustomVjp),
            _ => None,
        }
    }
}

struct TransformOption {
    key: Ident,
    value: Expr,
}

struct TransformSpec {
    kind: TransformKind,
    options: Vec<TransformOption>,
}

fn parse_key_value_options(
    kind: TransformKind,
    tokens: proc_macro2::TokenStream,
) -> syn::Result<Vec<TransformOption>> {
    let parser = |input: ParseStream<'_>| -> syn::Result<Vec<TransformOption>> {
        let mut parsed = Vec::new();
        let mut seen = Vec::<String>::new();
        while !input.is_empty() {
            let key: Ident = input.parse()?;
            let key_str = key.to_string();
            if seen.iter().any(|prev| prev == &key_str) {
                return Err(syn::Error::new_spanned(
                    &key,
                    format!("duplicate `{}` option `{key_str}`", kind.as_str()),
                ));
            }
            if !input.peek(Token![=]) {
                return Err(syn::Error::new_spanned(
                    &key,
                    format!("`{}` option `{key_str}` requires `= <expr>`", kind.as_str()),
                ));
            }
            input.parse::<Token![=]>()?;
            let value: Expr = input.parse()?;
            seen.push(key_str);
            parsed.push(TransformOption { key, value });
            if input.peek(Token![,]) {
                input.parse::<Token![,]>()?;
            } else if !input.is_empty() {
                return Err(input.error("expected `,` between transformation options"));
            }
        }
        Ok(parsed)
    };
    let options = parser.parse2(tokens)?;
    validate_transform_options(kind, &options)?;
    Ok(options)
}

fn validate_transform_options(
    kind: TransformKind,
    options: &[TransformOption],
) -> syn::Result<()> {
    let allowed: &[&str] = match kind {
        TransformKind::Jit => &[
            "options",
            "module_name",
            "compile_options",
            "donate_argnums",
            "static_argnums",
        ],
        TransformKind::Grad | TransformKind::ValueAndGrad => &[
            "options",
            "argnum",
            "argnums",
            "has_aux",
            "holomorphic",
            "allow_int",
        ],
        TransformKind::Vmap => &["options", "in_axes", "out_axes", "axis_name", "axis_size"],
        TransformKind::Remat | TransformKind::Checkpoint => &["options", "prevent_cse", "policy"],
        TransformKind::CustomJvp => &["nondiff_argnums", "jvp", "symbolic_zeros"],
        TransformKind::CustomVjp => &["nondiff_argnums", "fwd", "bwd", "symbolic_zeros"],
    };

    for option in options {
        let name = option.key.to_string();
        if !allowed.contains(&name.as_str()) {
            return Err(syn::Error::new_spanned(
                &option.key,
                format!("unknown `{}` option `{name}`", kind.as_str()),
            ));
        }
    }

    let has = |needle: &str| options.iter().any(|opt| opt.key == needle);
    if has("options") && options.len() > 1 {
        let opt_key = &options.iter().find(|opt| opt.key == "options").unwrap().key;
        return Err(syn::Error::new_spanned(
            opt_key,
            format!(
                "cannot combine `options` with individual `{}` option keys",
                kind.as_str()
            ),
        ));
    }

    match kind {
        TransformKind::Grad | TransformKind::ValueAndGrad => {
            if has("argnum") && has("argnums") {
                let key = &options.iter().find(|opt| opt.key == "argnum").unwrap().key;
                return Err(syn::Error::new_spanned(
                    key,
                    "cannot specify both `argnum` and `argnums`",
                ));
            }
        }
        TransformKind::CustomJvp => {
            if has("symbolic_zeros") && !has("jvp") {
                let key = &options
                    .iter()
                    .find(|opt| opt.key == "symbolic_zeros")
                    .unwrap()
                    .key;
                return Err(syn::Error::new_spanned(
                    key,
                    "custom_jvp option `symbolic_zeros` requires `jvp = ...`",
                ));
            }
        }
        TransformKind::CustomVjp => {
            let has_fwd = has("fwd");
            let has_bwd = has("bwd");
            if has_fwd != has_bwd {
                let key = &options
                    .iter()
                    .find(|opt| opt.key == "fwd" || opt.key == "bwd")
                    .unwrap()
                    .key;
                return Err(syn::Error::new_spanned(
                    key,
                    "custom_vjp requires both `fwd` and `bwd` options together",
                ));
            }
            if has("symbolic_zeros") && !(has_fwd && has_bwd) {
                let key = &options
                    .iter()
                    .find(|opt| opt.key == "symbolic_zeros")
                    .unwrap()
                    .key;
                return Err(syn::Error::new_spanned(
                    key,
                    "custom_vjp option `symbolic_zeros` requires both `fwd` and `bwd`",
                ));
            }
        }
        _ => {}
    }

    Ok(())
}

fn is_known_jax_prefix(prefix: &str) -> bool {
    if matches!(prefix, "jax" | "jax_macros" | "rust_jax" | "crate") {
        return true;
    }
    matches!(
        crate_name("rust-jax"),
        Ok(FoundCrate::Name(name)) if name == prefix
    )
}

fn recognize_transform_attr(attr: &syn::Attribute) -> Option<TransformKind> {
    let path = attr.path();
    let segments: Vec<&syn::PathSegment> = path.segments.iter().collect();
    match segments.as_slice() {
        [only] if only.arguments.is_empty() => {
            TransformKind::from_name(&only.ident.to_string())
        }
        [prefix, last]
            if prefix.arguments.is_empty()
                && last.arguments.is_empty()
                && is_known_jax_prefix(&prefix.ident.to_string()) =>
        {
            TransformKind::from_name(&last.ident.to_string())
        }
        _ => None,
    }
}

fn parse_stacked_transform_attr(
    kind: TransformKind,
    attr: &syn::Attribute,
) -> syn::Result<TransformSpec> {
    match &attr.meta {
        Meta::Path(_) => Ok(TransformSpec {
            kind,
            options: Vec::new(),
        }),
        Meta::List(list) => Ok(TransformSpec {
            kind,
            options: parse_key_value_options(kind, list.tokens.clone())?,
        }),
        Meta::NameValue(nv) => Err(syn::Error::new_spanned(
            nv,
            format!(
                "#[{}] does not accept `= value` syntax; use #[{}(...)]",
                kind.as_str(),
                kind.as_str()
            ),
        )),
    }
}

fn is_signed_int_lit(expr: &Expr) -> bool {
    match expr {
        Expr::Lit(ExprLit {
            lit: Lit::Int(_), ..
        }) => true,
        Expr::Unary(syn::ExprUnary {
            op: syn::UnOp::Neg(_),
            expr,
            ..
        }) => matches!(
            expr.as_ref(),
            Expr::Lit(ExprLit {
                lit: Lit::Int(_), ..
            })
        ),
        _ => false,
    }
}

fn usize_list_expr(expr: &Expr) -> proc_macro2::TokenStream {
    match expr {
        Expr::Tuple(tuple) => {
            let elems = &tuple.elems;
            quote!([#elems])
        }
        other => quote!(#other),
    }
}

fn vmap_axes_expr(expr: &Expr) -> proc_macro2::TokenStream {
    if is_signed_int_lit(expr) {
        quote!([::core::option::Option::Some(#expr)])
    } else if let Expr::Tuple(tuple) = expr {
        let elems = &tuple.elems;
        quote!([#elems])
    } else {
        quote!(#expr)
    }
}

fn wrap_with_transform(
    root: &proc_macro2::TokenStream,
    spec: &TransformSpec,
    inner: proc_macro2::TokenStream,
) -> proc_macro2::TokenStream {
    let find_opt = |name: &str| {
        spec.options
            .iter()
            .find(|opt| opt.key == name)
            .map(|opt| &opt.value)
    };

    match spec.kind {
        TransformKind::Jit => {
            if spec.options.is_empty() {
                quote!(#root::jit(#inner))
            } else if let Some(opts) = find_opt("options") {
                quote!(#root::jit_with_options(#inner, #opts))
            } else {
                let mut chain = quote!(#root::JitOptions::default());
                for opt in &spec.options {
                    let val = &opt.value;
                    match opt.key.to_string().as_str() {
                        "module_name" => chain = quote!(#chain.with_module_name(#val)),
                        "compile_options" => chain = quote!(#chain.with_compile_options(#val)),
                        "donate_argnums" => {
                            let arg = usize_list_expr(val);
                            chain = quote!(#chain.with_donate_argnums(#arg));
                        }
                        "static_argnums" => {
                            let arg = usize_list_expr(val);
                            chain = quote!(#chain.with_static_argnums(#arg));
                        }
                        _ => unreachable!("validated jit option"),
                    }
                }
                quote!(#root::jit_with_options(#inner, #chain))
            }
        }
        TransformKind::Grad | TransformKind::ValueAndGrad => {
            let (base_fn, opts_fn) = match spec.kind {
                TransformKind::Grad => (format_ident!("grad"), format_ident!("grad_with_options")),
                TransformKind::ValueAndGrad => (
                    format_ident!("value_and_grad"),
                    format_ident!("value_and_grad_with_options"),
                ),
                _ => unreachable!(),
            };
            if spec.options.is_empty() {
                quote!(#root::#base_fn(#inner))
            } else if let Some(opts) = find_opt("options") {
                quote!(#root::#opts_fn(#inner, #opts))
            } else {
                let mut chain = quote!(#root::GradOptions::default());
                for opt in &spec.options {
                    let val = &opt.value;
                    match opt.key.to_string().as_str() {
                        "argnum" => chain = quote!(#chain.with_argnum(#val)),
                        "argnums" => {
                            if matches!(
                                val,
                                Expr::Lit(ExprLit {
                                    lit: Lit::Int(_), ..
                                })
                            ) {
                                chain = quote!(#chain.with_argnum(#val));
                            } else {
                                let arg = usize_list_expr(val);
                                chain = quote!(#chain.with_argnums(#arg));
                            }
                        }
                        "has_aux" => chain = quote!(#chain.with_has_aux(#val)),
                        "holomorphic" => chain = quote!(#chain.with_holomorphic(#val)),
                        "allow_int" => chain = quote!(#chain.with_allow_int(#val)),
                        _ => unreachable!("validated grad option"),
                    }
                }
                quote!(#root::#opts_fn(#inner, #chain))
            }
        }
        TransformKind::Vmap => {
            if spec.options.is_empty() {
                quote!(#root::vmap(#inner))
            } else if let Some(opts) = find_opt("options") {
                quote!(#root::vmap_with_options(#inner, #opts))
            } else {
                let mut chain = quote!(#root::VmapOptions::default());
                for opt in &spec.options {
                    let val = &opt.value;
                    match opt.key.to_string().as_str() {
                        "in_axes" => {
                            let arg = vmap_axes_expr(val);
                            chain = quote!(#chain.with_in_axes(#arg));
                        }
                        "out_axes" => {
                            let arg = vmap_axes_expr(val);
                            chain = quote!(#chain.with_out_axes(#arg));
                        }
                        "axis_name" => chain = quote!(#chain.with_axis_name(#val)),
                        "axis_size" => chain = quote!(#chain.with_axis_size(#val)),
                        _ => unreachable!("validated vmap option"),
                    }
                }
                quote!(#root::vmap_with_options(#inner, #chain))
            }
        }
        TransformKind::Remat | TransformKind::Checkpoint => {
            let (base_fn, opts_fn) = match spec.kind {
                TransformKind::Remat => {
                    (format_ident!("remat"), format_ident!("remat_with_options"))
                }
                TransformKind::Checkpoint => (
                    format_ident!("checkpoint"),
                    format_ident!("checkpoint_with_options"),
                ),
                _ => unreachable!(),
            };
            if spec.options.is_empty() {
                quote!(#root::#base_fn(#inner))
            } else if let Some(opts) = find_opt("options") {
                quote!(#root::#opts_fn(#inner, #opts))
            } else {
                let mut chain = quote!(#root::RematOptions::default());
                for opt in &spec.options {
                    let val = &opt.value;
                    match opt.key.to_string().as_str() {
                        "prevent_cse" => chain = quote!(#chain.with_prevent_cse(#val)),
                        "policy" => chain = quote!(#chain.with_policy(#val)),
                        _ => unreachable!("validated remat option"),
                    }
                }
                quote!(#root::#opts_fn(#inner, #chain))
            }
        }
        TransformKind::CustomJvp => {
            let mut expr = quote!(#root::custom_jvp(#inner));
            if let Some(nondiff) = find_opt("nondiff_argnums") {
                let vec_expr = match nondiff {
                    Expr::Tuple(tuple) => {
                        let elems = &tuple.elems;
                        quote!(::std::vec![#elems])
                    }
                    other => {
                        quote!(::core::convert::Into::<::std::vec::Vec<usize>>::into(#other))
                    }
                };
                expr = quote!(#expr.with_nondiff_argnums(#vec_expr));
            }
            if let Some(jvp) = find_opt("jvp") {
                if let Some(sz) = find_opt("symbolic_zeros") {
                    expr = quote!(#expr.defjvp_with_symbolic_zeros(#jvp, #sz));
                } else {
                    expr = quote!(#expr.defjvp(#jvp));
                }
            }
            expr
        }
        TransformKind::CustomVjp => {
            let mut expr = quote!(#root::custom_vjp(#inner));
            if let Some(nondiff) = find_opt("nondiff_argnums") {
                let vec_expr = match nondiff {
                    Expr::Tuple(tuple) => {
                        let elems = &tuple.elems;
                        quote!(::std::vec![#elems])
                    }
                    other => {
                        quote!(::core::convert::Into::<::std::vec::Vec<usize>>::into(#other))
                    }
                };
                expr = quote!(#expr.with_nondiff_argnums(#vec_expr));
            }
            if let (Some(fwd), Some(bwd)) = (find_opt("fwd"), find_opt("bwd")) {
                if let Some(sz) = find_opt("symbolic_zeros") {
                    expr = quote!(#expr.defvjp_with_symbolic_zeros(#fwd, #bwd, #sz));
                } else {
                    expr = quote!(#expr.defvjp(#fwd, #bwd));
                }
            }
            expr
        }
    }
}

fn is_array_type(ty: &Type) -> bool {
    matches!(ty, Type::Path(path) if path.path.segments.last().is_some_and(|segment| segment.ident == "Array"))
}

fn expand_array_transform_attribute(
    mut item_fn: syn::ItemFn,
    outer_kind: TransformKind,
    outer_options: Vec<TransformOption>,
    root: &proc_macro2::TokenStream,
) -> syn::Result<proc_macro2::TokenStream> {
    if !(1..=4).contains(&item_fn.sig.inputs.len()) {
        return Err(syn::Error::new_spanned(
            &item_fn.sig.inputs,
            "Array transformations require one to four `&Array` arguments",
        ));
    }
    if !matches!(&item_fn.sig.output, ReturnType::Type(_, ty) if is_array_type(ty)) {
        return Err(syn::Error::new_spanned(
            &item_fn.sig.output,
            "Array transformations require an `Array` return type",
        ));
    }
    let mut transforms = vec![TransformSpec {
        kind: outer_kind,
        options: outer_options,
    }];
    let mut retained_attrs = Vec::new();
    for attr in item_fn.attrs.drain(..) {
        if let Some(kind) = recognize_transform_attr(&attr) {
            transforms.push(parse_stacked_transform_attr(kind, &attr)?);
        } else {
            retained_attrs.push(attr);
        }
    }
    if transforms.iter().any(|spec| {
        matches!(
            spec.kind,
            TransformKind::CustomJvp | TransformKind::CustomVjp
        )
    }) {
        return Err(syn::Error::new_spanned(
            &item_fn.sig,
            "custom derivative attributes require the CoreIrValue slice signature",
        ));
    }

    let vis = &item_fn.vis;
    let block = &item_fn.block;
    let mut inner_sig = item_fn.sig.clone();
    inner_sig.ident = format_ident!("__jax_inner");
    let mut outer_sig = item_fn.sig.clone();
    let args: Vec<_> = (0..outer_sig.inputs.len())
        .map(|i| format_ident!("__jax_arg_{i}"))
        .collect();
    for (input, arg) in outer_sig.inputs.iter_mut().zip(&args) {
        if let syn::FnArg::Typed(input) = input {
            input.pat = Box::new(syn::parse_quote!(#arg));
        }
    }
    if transforms
        .iter()
        .any(|spec| spec.kind == TransformKind::ValueAndGrad)
    {
        outer_sig.output = syn::parse_quote!(-> (#root::Array, #root::Array));
    }
    let generic_args: Vec<_> = item_fn
        .sig
        .generics
        .params
        .iter()
        .filter_map(|param| match param {
            syn::GenericParam::Type(param) => {
                let ident = &param.ident;
                Some(quote!(#ident))
            }
            syn::GenericParam::Const(param) => {
                let ident = &param.ident;
                Some(quote!(#ident))
            }
            syn::GenericParam::Lifetime(_) => None,
        })
        .collect();
    let mut composed = if generic_args.is_empty() {
        quote!(__jax_inner)
    } else {
        quote!(__jax_inner::<#(#generic_args),*>)
    };
    for spec in transforms.iter().rev() {
        composed = wrap_with_transform(root, spec, composed);
    }
    let call_body = if transforms
        .iter()
        .any(|spec| spec.kind == TransformKind::Jit)
        && generic_args.is_empty()
    {
        let arg_types = args.iter().map(|_| quote!(&#root::Array));
        let ReturnType::Type(_, output) = &outer_sig.output else {
            unreachable!()
        };
        quote! {
            ::std::thread_local! {
                static __JAX_CACHED: ::std::cell::OnceCell<
                    ::std::boxed::Box<dyn ::core::ops::Fn(#(#arg_types),*) -> #output>
                > = const { ::std::cell::OnceCell::new() };
            }
            __JAX_CACHED.with(|cell| {
                let callable = cell.get_or_init(|| ::std::boxed::Box::new(#composed));
                callable(#(#args),*)
            })
        }
    } else {
        quote! {
            let callable = #composed;
            callable(#(#args),*)
        }
    };
    Ok(quote! {
        #(#retained_attrs)*
        #vis #outer_sig {
            #inner_sig #block
            #call_body
        }
    })
}

fn expand_transform_attribute(
    outer_kind: TransformKind,
    attr: proc_macro2::TokenStream,
    item: proc_macro2::TokenStream,
    root: proc_macro2::TokenStream,
) -> syn::Result<proc_macro2::TokenStream> {
    let outer_options = parse_key_value_options(outer_kind, attr)?;
    let mut item_fn = syn::parse2::<syn::ItemFn>(item).map_err(|err| {
        syn::Error::new(
            err.span(),
            format!("#[{}] can only be applied to a function", outer_kind.as_str()),
        )
    })?;

    let outer_name = outer_kind.as_str();
    if item_fn.sig.constness.is_some()
        || item_fn.sig.asyncness.is_some()
        || !matches!(item_fn.sig.safety, Safety::Default)
        || item_fn.sig.abi.is_some()
    {
        return Err(syn::Error::new_spanned(
            &item_fn.sig,
            format!("#[{outer_name}] requires a safe, synchronous Rust function"),
        ));
    }
    if item_fn.sig.variadic.is_some() {
        return Err(syn::Error::new_spanned(
            &item_fn.sig,
            format!("#[{outer_name}] does not support variadic functions"),
        ));
    }
    if let Some(receiver) = item_fn.sig.receiver() {
        return Err(syn::Error::new_spanned(
            receiver,
            format!("#[{outer_name}] cannot be applied to a method with a `self` receiver"),
        ));
    }
    if !item_fn.sig.inputs.is_empty()
        && item_fn.sig.inputs.iter().all(|input| {
            matches!(input, syn::FnArg::Typed(input) if matches!(input.ty.as_ref(), Type::Reference(reference) if reference.mutability.is_none() && is_array_type(&reference.elem)))
        })
    {
        return expand_array_transform_attribute(item_fn, outer_kind, outer_options, &root);
    }
    if item_fn.sig.inputs.len() != 1 {
        return Err(syn::Error::new_spanned(
            &item_fn.sig.inputs,
            format!("#[{outer_name}] requires a function taking one `&[CoreIrValue]` argument"),
        ));
    }
    if matches!(item_fn.sig.output, ReturnType::Default) {
        return Err(syn::Error::new_spanned(
            &item_fn.sig,
            format!(
                "#[{outer_name}] requires a function returning `Result<Vec<CoreIrValue>, CoreIrError>`"
            ),
        ));
    }

    let arg_ty = match item_fn.sig.inputs.first().expect("checked len == 1") {
        syn::FnArg::Typed(pat_type) => {
            if matches!(pat_type.ty.as_ref(), Type::ImplTrait(_)) {
                return Err(syn::Error::new_spanned(
                    &pat_type.ty,
                    format!(
                        "#[{outer_name}] argument type must be a concrete `&[CoreIrValue]` slice, not `impl Trait`"
                    ),
                ));
            }
            (*pat_type.ty).clone()
        }
        syn::FnArg::Receiver(receiver) => {
            return Err(syn::Error::new_spanned(
                receiver,
                format!("#[{outer_name}] cannot be applied to a method with a `self` receiver"),
            ));
        }
    };

    // Collect stacked JAX transformation attributes in top-to-bottom order
    // (outermost first, innermost last), preserving non-transform attributes.
    let mut transforms = vec![TransformSpec {
        kind: outer_kind,
        options: outer_options,
    }];
    let mut retained_attrs = Vec::new();
    for attr in item_fn.attrs.drain(..) {
        if let Some(stacked_kind) = recognize_transform_attr(&attr) {
            transforms.push(parse_stacked_transform_attr(stacked_kind, &attr)?);
        } else {
            retained_attrs.push(attr);
        }
    }

    let vis = &item_fn.vis;
    let block = &item_fn.block;

    let mut inner_sig = item_fn.sig.clone();
    inner_sig.ident = format_ident!("__jax_inner");

    let mut outer_sig = item_fn.sig.clone();
    if let Some(syn::FnArg::Typed(pat_type)) = outer_sig.inputs.first_mut() {
        pat_type.pat = syn::parse_quote!(__jax_args);
        pat_type.ty = Box::new(arg_ty);
    }

    let mut turbofish_args = Vec::new();
    for param in &item_fn.sig.generics.params {
        match param {
            syn::GenericParam::Type(ty_param) => {
                let ident = &ty_param.ident;
                turbofish_args.push(quote!(#ident));
            }
            syn::GenericParam::Const(const_param) => {
                let ident = &const_param.ident;
                turbofish_args.push(quote!(#ident));
            }
            syn::GenericParam::Lifetime(_) => {}
        }
    }
    let has_type_or_const_generics = !turbofish_args.is_empty();
    let inner_ref = if has_type_or_const_generics {
        quote!(__jax_inner::<#(#turbofish_args),*>)
    } else {
        quote!(__jax_inner)
    };

    // Fold innermost-to-outermost to preserve Python decorator order:
    //   #[jax::jit]
    //   #[jax::grad]
    //   fn f(...)  ==>  ::jax::jit(::jax::grad(__jax_inner))
    let mut composed = inner_ref;
    for spec in transforms.iter().rev() {
        composed = wrap_with_transform(&root, spec, composed);
    }

    let has_jit = transforms.iter().any(|spec| spec.kind == TransformKind::Jit);
    let call_body = if has_jit && !has_type_or_const_generics {
        quote! {
            ::std::thread_local! {
                static __JAX_CACHED: ::std::cell::OnceCell<::std::boxed::Box<dyn #root::JaxCallable>> =
                    const { ::std::cell::OnceCell::new() };
            }
            __JAX_CACHED.with(|__jax_cell| {
                let __jax_callable = __jax_cell.get_or_init(|| {
                    ::std::boxed::Box::new(#composed)
                });
                #root::JaxCallable::call_values(__jax_callable.as_ref(), __jax_args)
            })
        }
    } else {
        quote! {
            let __jax_callable = #composed;
            #root::JaxCallable::call_values(&__jax_callable, __jax_args)
        }
    };

    Ok(quote! {
        #(#retained_attrs)*
        #vis #outer_sig {
            #inner_sig #block
            #call_body
        }
    })
}

fn transform_attribute(kind: TransformKind, attr: TokenStream, item: TokenStream) -> TokenStream {
    match expand_transform_attribute(kind, attr.into(), item.into(), jax_crate_path()) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.into_compile_error().into(),
    }
}

/// Apply `jax::jit` as a decorator attribute to a Rust function.
#[proc_macro_attribute]
pub fn jit(attr: TokenStream, item: TokenStream) -> TokenStream {
    transform_attribute(TransformKind::Jit, attr, item)
}

/// Apply `jax::grad` as a decorator attribute to a Rust function.
#[proc_macro_attribute]
pub fn grad(attr: TokenStream, item: TokenStream) -> TokenStream {
    transform_attribute(TransformKind::Grad, attr, item)
}

/// Apply `jax::value_and_grad` as a decorator attribute to a Rust function.
#[proc_macro_attribute]
pub fn value_and_grad(attr: TokenStream, item: TokenStream) -> TokenStream {
    transform_attribute(TransformKind::ValueAndGrad, attr, item)
}

/// Apply `jax::vmap` as a decorator attribute to a Rust function.
#[proc_macro_attribute]
pub fn vmap(attr: TokenStream, item: TokenStream) -> TokenStream {
    transform_attribute(TransformKind::Vmap, attr, item)
}

/// Apply `jax::remat` as a decorator attribute to a Rust function.
#[proc_macro_attribute]
pub fn remat(attr: TokenStream, item: TokenStream) -> TokenStream {
    transform_attribute(TransformKind::Remat, attr, item)
}

/// Apply `jax::checkpoint` as a decorator attribute to a Rust function.
#[proc_macro_attribute]
pub fn checkpoint(attr: TokenStream, item: TokenStream) -> TokenStream {
    transform_attribute(TransformKind::Checkpoint, attr, item)
}

/// Apply `jax::custom_jvp` as a decorator attribute to a Rust function.
#[proc_macro_attribute]
pub fn custom_jvp(attr: TokenStream, item: TokenStream) -> TokenStream {
    transform_attribute(TransformKind::CustomJvp, attr, item)
}

/// Apply `jax::custom_vjp` as a decorator attribute to a Rust function.
#[proc_macro_attribute]
pub fn custom_vjp(attr: TokenStream, item: TokenStream) -> TokenStream {
    transform_attribute(TransformKind::CustomVjp, attr, item)
}

#[cfg(test)]
mod transform_tests {
    use super::*;

    fn expand_str(
        kind: TransformKind,
        attr: proc_macro2::TokenStream,
        item: proc_macro2::TokenStream,
    ) -> String {
        expand_transform_attribute(kind, attr, item, quote!(::jax))
            .expect("expected valid expansion")
            .to_string()
    }

    fn expand_err(
        kind: TransformKind,
        attr: proc_macro2::TokenStream,
        item: proc_macro2::TokenStream,
    ) -> String {
        expand_transform_attribute(kind, attr, item, quote!(::jax))
            .expect_err("expected compile error")
            .to_string()
    }

    #[test]
    fn array_signatures_accept_all_arities_and_transform_forms() {
        for arity in 1..=4 {
            let args: Vec<_> = (0..arity).map(|i| format_ident!("x{i}")).collect();
            for kind in [
                TransformKind::Jit,
                TransformKind::Grad,
                TransformKind::ValueAndGrad,
                TransformKind::Vmap,
                TransformKind::Remat,
                TransformKind::Checkpoint,
            ] {
                let tokens = expand_transform_attribute(
                    kind,
                    quote!(),
                    quote! {
                        pub fn f(#(#args: &::jax::Array),*) -> ::jax::Array {
                            x0.clone()
                        }
                    },
                    quote!(::jax),
                )
                .unwrap();
                syn::parse2::<syn::File>(tokens.clone()).expect("valid expanded Rust syntax");
                let out = tokens.to_string();
                assert!(out.contains("callable (__jax_arg_0"), "{out}");
                assert!(!out.contains("call_values"), "{out}");
                assert_eq!(
                    out.contains("thread_local"),
                    kind == TransformKind::Jit,
                    "{out}"
                );
                if kind == TransformKind::ValueAndGrad {
                    assert!(
                        out.contains("-> (:: jax :: Array , :: jax :: Array)"),
                        "{out}"
                    );
                }
            }
        }
    }

    #[test]
    fn array_stacked_transforms_preserve_order_and_validate_signature() {
        let out = expand_str(
            TransformKind::Jit,
            quote!(),
            quote! {
                #[jax::vmap]
                #[jax::grad]
                fn loss(x: &jax::Array) -> jax::Array { x * x }
            },
        );
        assert!(
            out.contains(":: jax :: jit (:: jax :: vmap (:: jax :: grad (__jax_inner)))"),
            "{out}"
        );
        assert!(
            out.contains("dyn :: core :: ops :: Fn (& :: jax :: Array) -> jax :: Array"),
            "{out}"
        );
        assert!(expand_err(TransformKind::Grad, quote!(), quote! {
            fn f(a: &jax::Array, b: &jax::Array, c: &jax::Array, d: &jax::Array, e: &jax::Array) -> jax::Array { a.clone() }
        }).contains("one to four"));
        assert!(
            expand_err(
                TransformKind::Grad,
                quote!(),
                quote! {
                    fn f(x: &jax::Array) -> f32 { 1.0 }
                }
            )
            .contains("`Array` return type")
        );
    }

    #[test]
    fn single_jit_uses_thread_local_cache_and_shared_core() {
        let out = expand_str(
            TransformKind::Jit,
            quote!(),
            quote! {
                pub fn f(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
                    Ok(args.to_vec())
                }
            },
        );
        assert!(out.contains(":: std :: thread_local !"), "{out}");
        assert!(out.contains(":: jax :: jit (__jax_inner)"), "{out}");
        assert!(out.contains(":: jax :: JaxCallable :: call_values"), "{out}");
    }

    #[test]
    fn stacked_jit_over_grad_preserves_python_decorator_order() {
        let out = expand_str(
            TransformKind::Jit,
            quote!(),
            quote! {
                #[jax::grad]
                fn f(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
                    Ok(args.to_vec())
                }
            },
        );
        assert!(
            out.contains(":: jax :: jit (:: jax :: grad (__jax_inner))"),
            "expected jit(grad(f)), got: {out}"
        );
        assert!(!out.contains("# [jax :: grad]"), "stacked attr should be consumed: {out}");
    }

    #[test]
    fn stacked_three_decorators_and_options_compose_innermost_first() {
        let out = expand_str(
            TransformKind::Jit,
            quote!(module_name = "m"),
            quote! {
                #[allow(dead_code)]
                #[jax::vmap(in_axes = 0)]
                #[grad(argnums = 1)]
                fn f(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
                    Ok(args.to_vec())
                }
            },
        );
        assert!(out.contains("# [allow (dead_code)]"), "{out}");
        assert!(
            out.contains(":: jax :: jit_with_options (:: jax :: vmap_with_options (:: jax :: grad_with_options (__jax_inner , :: jax :: GradOptions :: default () . with_argnum (1)) , :: jax :: VmapOptions :: default () . with_in_axes ([:: core :: option :: Option :: Some (0)])) , :: jax :: JitOptions :: default () . with_module_name (\"m\"))"),
            "{out}"
        );
    }

    #[test]
    fn stacked_grad_over_grad_and_non_jit_avoids_thread_local_box() {
        let out = expand_str(
            TransformKind::Grad,
            quote!(),
            quote! {
                #[jax::grad]
                fn d2f(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
                    Ok(args.to_vec())
                }
            },
        );
        assert!(
            out.contains(":: jax :: grad (:: jax :: grad (__jax_inner))"),
            "{out}"
        );
        assert!(!out.contains("thread_local"), "{out}");
    }

    #[test]
    fn all_eight_transform_options_expand_to_shared_core() {
        let sample = quote! {
            fn f(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
                Ok(args.to_vec())
            }
        };

        let vag = expand_str(
            TransformKind::ValueAndGrad,
            quote!(argnums = (0, 1), has_aux = true, holomorphic = false, allow_int = true),
            sample.clone(),
        );
        assert!(
            vag.contains(":: jax :: value_and_grad_with_options (__jax_inner , :: jax :: GradOptions :: default () . with_argnums ([0 , 1]) . with_has_aux (true) . with_holomorphic (false) . with_allow_int (true))"),
            "{vag}"
        );

        let vmap_neg = expand_str(
            TransformKind::Vmap,
            quote!(in_axes = -1, out_axes = [Some(0)], axis_name = "batch", axis_size = 4),
            sample.clone(),
        );
        assert!(
            vmap_neg.contains(". with_in_axes ([:: core :: option :: Option :: Some (- 1)])"),
            "{vmap_neg}"
        );
        assert!(vmap_neg.contains(". with_axis_name (\"batch\")"), "{vmap_neg}");
        assert!(vmap_neg.contains(". with_axis_size (4)"), "{vmap_neg}");

        let remat = expand_str(
            TransformKind::Remat,
            quote!(prevent_cse = false),
            sample.clone(),
        );
        assert!(
            remat.contains(":: jax :: remat_with_options (__jax_inner , :: jax :: RematOptions :: default () . with_prevent_cse (false))"),
            "{remat}"
        );

        let ckpt = expand_str(TransformKind::Checkpoint, quote!(), sample.clone());
        assert!(ckpt.contains(":: jax :: checkpoint (__jax_inner)"), "{ckpt}");

        let cjvp = expand_str(
            TransformKind::CustomJvp,
            quote!(nondiff_argnums = (0,), jvp = my_jvp, symbolic_zeros = true),
            sample.clone(),
        );
        assert!(
            cjvp.contains(":: jax :: custom_jvp (__jax_inner) . with_nondiff_argnums (:: std :: vec ! [0 ,]) . defjvp_with_symbolic_zeros (my_jvp , true)"),
            "{cjvp}"
        );

        let cvjp = expand_str(
            TransformKind::CustomVjp,
            quote!(nondiff_argnums = [1], fwd = my_fwd, bwd = my_bwd),
            sample,
        );
        assert!(
            cvjp.contains(":: jax :: custom_vjp (__jax_inner) . with_nondiff_argnums (:: core :: convert :: Into :: < :: std :: vec :: Vec < usize >> :: into ([1])) . defvjp (my_fwd , my_bwd)"),
            "{cvjp}"
        );
    }

    #[test]
    fn lifetime_and_const_generic_functions_expand_cleanly() {
        let with_lifetime = expand_str(
            TransformKind::Jit,
            quote!(),
            quote! {
                fn f<'a>(args: &'a [CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
                    Ok(args.to_vec())
                }
            },
        );
        assert!(with_lifetime.contains(":: std :: thread_local !"), "{with_lifetime}");
        assert!(with_lifetime.contains(":: jax :: jit (__jax_inner)"), "{with_lifetime}");

        let with_const_generic = expand_str(
            TransformKind::Jit,
            quote!(),
            quote! {
                fn f<const N: usize>(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
                    let _ = N;
                    Ok(args.to_vec())
                }
            },
        );
        assert!(!with_const_generic.contains("thread_local"), "{with_const_generic}");
        assert!(
            with_const_generic.contains(":: jax :: jit (__jax_inner :: < N >)"),
            "{with_const_generic}"
        );
    }

    #[test]
    fn invalid_syntax_and_signatures_emit_clear_diagnostics() {
        let valid_fn = quote! {
            fn f(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
                Ok(args.to_vec())
            }
        };

        assert!(
            expand_err(TransformKind::Jit, quote!(bogus = 1), valid_fn.clone())
                .contains("unknown `jit` option `bogus`")
        );
        assert!(
            expand_err(
                TransformKind::Jit,
                quote!(module_name = "a", module_name = "b"),
                valid_fn.clone()
            )
            .contains("duplicate `jit` option `module_name`")
        );
        assert!(
            expand_err(
                TransformKind::Grad,
                quote!(options = opts, argnum = 0),
                valid_fn.clone()
            )
            .contains("cannot combine `options` with individual `grad` option keys")
        );
        assert!(
            expand_err(
                TransformKind::Grad,
                quote!(argnum = 0, argnums = [0]),
                valid_fn.clone()
            )
            .contains("cannot specify both `argnum` and `argnums`")
        );
        assert!(
            expand_err(
                TransformKind::CustomJvp,
                quote!(symbolic_zeros = true),
                valid_fn.clone()
            )
            .contains("requires `jvp = ...`")
        );
        assert!(
            expand_err(TransformKind::CustomVjp, quote!(fwd = f), valid_fn.clone())
                .contains("requires both `fwd` and `bwd`")
        );
        assert!(
            expand_err(TransformKind::Jit, quote!(), quote!(struct NotAFn;))
                .contains("can only be applied to a function")
        );
        assert!(
            expand_err(
                TransformKind::Jit,
                quote!(),
                quote!(async fn f(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> { Ok(vec![]) })
            )
            .contains("safe, synchronous Rust function")
        );
        assert!(
            expand_err(
                TransformKind::Grad,
                quote!(),
                quote!(fn f() -> Result<Vec<CoreIrValue>, CoreIrError> { Ok(vec![]) })
            )
            .contains("taking one `&[CoreIrValue]` argument")
        );
        assert!(
            expand_err(
                TransformKind::Vmap,
                quote!(),
                quote!(fn f(args: &[CoreIrValue]) {})
            )
            .contains("returning `Result<Vec<CoreIrValue>, CoreIrError>`")
        );
        assert!(
            expand_err(
                TransformKind::Jit,
                quote!(),
                quote! {
                    #[jax::grad(unknown_inner = 1)]
                    fn f(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
                        Ok(args.to_vec())
                    }
                }
            )
            .contains("unknown `grad` option `unknown_inner`")
        );
        assert!(
            expand_err(
                TransformKind::Jit,
                quote!(),
                quote! {
                    #[jax::grad = 1]
                    fn f(args: &[CoreIrValue]) -> Result<Vec<CoreIrValue>, CoreIrError> {
                        Ok(args.to_vec())
                    }
                }
            )
            .contains("does not accept `= value` syntax")
        );
    }
}
