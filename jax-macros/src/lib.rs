use proc_macro::TokenStream;
use proc_macro_crate::{FoundCrate, crate_name};
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream, Parser};
use syn::punctuated::Punctuated;
use syn::{
    Expr, ExprLit, Fields, Ident, ImplItemFn, Item, ItemFn, ItemStruct, Lit, LitBool, LitInt,
    LitStr, Meta, ReceiverKind, ReturnType, Safety, Token, Type, bracketed, parenthesized,
    parse_macro_input,
};

fn jax_crate_path() -> proc_macro2::TokenStream {
    match crate_name("rust-jax") {
        Ok(FoundCrate::Itself) => quote!(::jax),
        Ok(FoundCrate::Name(name)) => {
            if name == "rust_jax" {
                quote!(::jax)
            } else {
                let name = syn::Ident::new(&name, proc_macro2::Span::call_site());
                quote!(::#name)
            }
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
}

fn parse_field_attributes(field: &mut syn::Field) -> syn::Result<Option<FieldDefault>> {
    let mut retained = Vec::new();
    let mut default = None;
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
            let Meta::NameValue(name_value) = option else {
                return Err(syn::Error::new_spanned(
                    list,
                    "dataclass field options must be `default = false` or `default_factory = path`",
                ));
            };
            if name_value.path.is_ident("default") {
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
            } else if name_value.path.is_ident("default_factory") {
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
            } else {
                return Err(syn::Error::new_spanned(
                    name_value,
                    "unknown dataclass field option",
                ));
            }
        }
    }
    field.attrs = retained;
    Ok(default)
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
        let default = match parse_field_attributes(field) {
            Ok(default) => default,
            Err(error) => return error.into_compile_error().into(),
        };
        infos.push(FieldInfo {
            ident,
            ty: field.ty.clone(),
            default,
        });
    }

    let mut saw_default = false;
    for field in &infos {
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
    let generated = if options.init == InitMode::Generated {
        let required = infos
            .iter()
            .filter(|field| field.default.is_none())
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

fn parse_signed_isize(input: ParseStream) -> syn::Result<isize> {
    let neg = input.parse::<Option<Token![-]>>()?.is_some();
    let lit = input.parse::<LitInt>()?;
    let val = lit.base10_parse::<isize>()?;
    Ok(if neg { -val } else { val })
}

fn parse_delimited_or_single<T>(
    input: ParseStream,
    mut parse_item: impl FnMut(ParseStream) -> syn::Result<T>,
) -> syn::Result<Vec<T>> {
    let content;
    if input.peek(syn::token::Bracket) {
        bracketed!(content in input);
    } else if input.peek(syn::token::Paren) {
        parenthesized!(content in input);
    } else {
        return Ok(vec![parse_item(input)?]);
    }
    let mut items = Vec::new();
    while !content.is_empty() {
        items.push(parse_item(&content)?);
        if content.peek(Token![,]) {
            content.parse::<Token![,]>()?;
        } else if !content.is_empty() {
            return Err(content.error("expected `,` between attribute list elements"));
        }
    }
    Ok(items)
}

fn parse_isize_list(input: ParseStream) -> syn::Result<Vec<isize>> {
    parse_delimited_or_single(input, parse_signed_isize)
}

fn parse_string_list(input: ParseStream) -> syn::Result<Vec<String>> {
    parse_delimited_or_single(input, |s| Ok(s.parse::<LitStr>()?.value()))
}

fn parse_key_value_options(
    input: ParseStream,
    mut on_entry: impl FnMut(&str, &Ident, ParseStream) -> syn::Result<()>,
) -> syn::Result<()> {
    while !input.is_empty() {
        let key: Ident = input.parse()?;
        input.parse::<Token![=]>()?;
        let key_name = key.to_string();
        on_entry(&key_name, &key, input)?;
        if input.peek(Token![,]) {
            input.parse::<Token![,]>()?;
        } else if !input.is_empty() {
            return Err(input.error("expected `,` between attribute options"));
        }
    }
    Ok(())
}

#[derive(Default)]
struct JitAttrOptions {
    static_argnums: Vec<isize>,
    static_argnames: Vec<String>,
    donate_argnums: Vec<isize>,
    donate_argnames: Vec<String>,
    keep_unused: bool,
    inline: bool,
    backend: Option<String>,
}

impl Parse for JitAttrOptions {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let mut opts = Self::default();
        parse_key_value_options(input, |name, key, s| match name {
            "static_argnums" => {
                opts.static_argnums = parse_isize_list(s)?;
                Ok(())
            }
            "static_argnames" => {
                opts.static_argnames = parse_string_list(s)?;
                Ok(())
            }
            "donate_argnums" => {
                opts.donate_argnums = parse_isize_list(s)?;
                Ok(())
            }
            "donate_argnames" => {
                opts.donate_argnames = parse_string_list(s)?;
                Ok(())
            }
            "keep_unused" => {
                opts.keep_unused = s.parse::<LitBool>()?.value();
                Ok(())
            }
            "inline" => {
                opts.inline = s.parse::<LitBool>()?.value();
                Ok(())
            }
            "backend" => {
                opts.backend = Some(s.parse::<LitStr>()?.value());
                Ok(())
            }
            _ => Err(syn::Error::new_spanned(key, "unknown jit attribute option")),
        })?;
        Ok(opts)
    }
}

/// Attach `jax.jit` configuration metadata to a Rust function while leaving the
/// decorated item unchanged and callable.
#[proc_macro_attribute]
pub fn jit(attr: TokenStream, item: TokenStream) -> TokenStream {
    let options = if attr.is_empty() {
        JitAttrOptions::default()
    } else {
        parse_macro_input!(attr as JitAttrOptions)
    };
    let item = parse_macro_input!(item as ItemFn);
    let root = jax_crate_path();
    let vis = &item.vis;
    let options_fn = format_ident!("__jax_jit_options_{}", item.sig.ident);

    let static_argnums = &options.static_argnums;
    let static_argnames = &options.static_argnames;
    let donate_argnums = &options.donate_argnums;
    let donate_argnames = &options.donate_argnames;
    let keep_unused = options.keep_unused;
    let inline = options.inline;
    let compiler_options = match &options.backend {
        Some(backend) => quote! {
            ::core::option::Option::Some({
                let mut opts = #root::_src::stages::CompilerOptions::new();
                opts.insert(
                    ::std::string::String::from("backend"),
                    ::std::sync::Arc::new(::std::string::String::from(#backend))
                        as #root::_src::core::CoreIrValue,
                );
                opts
            })
        },
        None => quote!(::core::option::Option::None),
    };

    quote! {
        #item

        #[doc(hidden)]
        #vis fn #options_fn() -> #root::_src::api::JitOptions {
            #root::_src::api::JitOptions {
                static_argnums: ::std::vec![#(#static_argnums),*],
                static_argnames: ::std::vec![#(::std::string::String::from(#static_argnames)),*],
                donate_argnums: ::std::vec![#(#donate_argnums),*],
                donate_argnames: ::std::vec![#(::std::string::String::from(#donate_argnames)),*],
                keep_unused: #keep_unused,
                inline: #inline,
                compiler_options: #compiler_options,
            }
        }
    }
    .into()
}

#[derive(Default)]
struct CustomDerivAttrOptions {
    nondiff_argnums: Vec<isize>,
    nondiff_argnames: Vec<String>,
}

impl Parse for CustomDerivAttrOptions {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let mut opts = Self::default();
        parse_key_value_options(input, |name, key, s| match name {
            "nondiff_argnums" => {
                opts.nondiff_argnums = parse_isize_list(s)?;
                Ok(())
            }
            "nondiff_argnames" => {
                opts.nondiff_argnames = parse_string_list(s)?;
                Ok(())
            }
            _ => Err(syn::Error::new_spanned(
                key,
                "unknown custom derivative attribute option",
            )),
        })?;
        Ok(opts)
    }
}

fn expand_custom_deriv_attr(
    attr: TokenStream,
    item: TokenStream,
    helper_prefix: &str,
) -> TokenStream {
    let options = if attr.is_empty() {
        CustomDerivAttrOptions::default()
    } else {
        match syn::parse::<CustomDerivAttrOptions>(attr) {
            Ok(parsed) => parsed,
            Err(err) => return err.into_compile_error().into(),
        }
    };
    let item = match syn::parse::<ItemFn>(item) {
        Ok(parsed) => parsed,
        Err(err) => return err.into_compile_error().into(),
    };
    let vis = &item.vis;
    let helper_fn = format_ident!("{}{}", helper_prefix, item.sig.ident);
    let nondiff_argnums = &options.nondiff_argnums;
    let nondiff_argnames = &options.nondiff_argnames;

    quote! {
        #item

        #[doc(hidden)]
        #vis fn #helper_fn() -> (::std::vec::Vec<isize>, ::std::vec::Vec<::std::string::String>) {
            (
                ::std::vec![#(#nondiff_argnums),*],
                ::std::vec![#(::std::string::String::from(#nondiff_argnames)),*],
            )
        }
    }
    .into()
}

/// Attach `jax.custom_jvp` nondiff metadata to a Rust function while leaving
/// the original item unchanged and callable.
#[proc_macro_attribute]
pub fn custom_jvp(attr: TokenStream, item: TokenStream) -> TokenStream {
    expand_custom_deriv_attr(attr, item, "__jax_custom_jvp_nondiff_")
}

/// Attach `jax.custom_vjp` nondiff metadata to a Rust function while leaving
/// the original item unchanged and callable.
#[proc_macro_attribute]
pub fn custom_vjp(attr: TokenStream, item: TokenStream) -> TokenStream {
    expand_custom_deriv_attr(attr, item, "__jax_custom_vjp_nondiff_")
}
