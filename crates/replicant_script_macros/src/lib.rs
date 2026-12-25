//! Procedural macros for Replicant Rust scripting (`#[derive(ScriptProperties)]`
//! and `#[derive(ScriptComponent)]`).

use proc_macro::TokenStream;
use quote::quote;
use syn::{
    Data, DeriveInput, Expr, Fields, GenericArgument, Lit, Meta, PathArguments, Type,
    parse_macro_input,
};

/// Derives `replicant_script_sdk::HasPropertySchema` for a struct, inspecting fields and
/// optional `#[prop(...)]` attributes (`min`, `max`, `step`, `display`, `skip`).
///
/// Fields annotated with `#[serde(skip)]` or `#[prop(skip)]` are excluded from the schema.
#[proc_macro_derive(ScriptProperties, attributes(prop))]
pub fn derive_script_properties(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    expand_schema_impl(&input, false)
        .unwrap_or_else(|e| e.to_compile_error())
        .into()
}

/// Derives both `replicant_script_sdk::HasPropertySchema` and
/// `replicant_script_sdk::ScriptComponent` for a user-defined ECS script component.
///
/// Supports an optional struct-level `#[script(domain = "2d" | "3d" | "shared")]` attribute
/// (defaults to `"shared"`).
#[proc_macro_derive(ScriptComponent, attributes(prop, script))]
pub fn derive_script_component(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    expand_schema_impl(&input, true)
        .unwrap_or_else(|e| e.to_compile_error())
        .into()
}

fn parse_script_domain_attr(attrs: &[syn::Attribute]) -> syn::Result<proc_macro2::TokenStream> {
    let mut domain_tok = quote!(::replicant_script_sdk::ScriptComponentDomain::Shared);

    for attr in attrs {
        if !attr.path().is_ident("script") {
            continue;
        }
        attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("domain") {
                let value: Expr = meta.value()?.parse()?;
                if let Expr::Lit(expr_lit) = value
                    && let Lit::Str(s) = expr_lit.lit
                {
                    domain_tok = match s.value().to_ascii_lowercase().as_str() {
                        "2d" | "only2d" => {
                            quote!(::replicant_script_sdk::ScriptComponentDomain::Only2D)
                        }
                        "3d" | "only3d" => {
                            quote!(::replicant_script_sdk::ScriptComponentDomain::Only3D)
                        }
                        "shared" | "both" => {
                            quote!(::replicant_script_sdk::ScriptComponentDomain::Shared)
                        }
                        other => {
                            return Err(syn::Error::new_spanned(
                                s,
                                format!(
                                    "unknown #[script(domain = \"{other}\")] value; expected \"2d\", \"3d\", or \"shared\""
                                ),
                            ));
                        }
                    };
                    return Ok(());
                }
                return Err(meta.error("expected string literal for `domain`"));
            }
            Err(meta.error("unknown #[script(...)] attribute; expected `domain`"))
        })?;
    }

    Ok(domain_tok)
}

struct PropAttrs {
    skip: bool,
    display: Option<String>,
    min: Option<f64>,
    max: Option<f64>,
    step: Option<f64>,
}

impl Default for PropAttrs {
    fn default() -> Self {
        Self {
            skip: false,
            display: None,
            min: None,
            max: None,
            step: None,
        }
    }
}

fn parse_prop_attrs(attrs: &[syn::Attribute]) -> syn::Result<PropAttrs> {
    let mut out = PropAttrs::default();

    for attr in attrs {
        if attr.path().is_ident("serde") {
            let _ = attr.parse_nested_meta(|meta| {
                if meta.path.is_ident("skip") {
                    out.skip = true;
                }
                Ok(())
            });
            continue;
        }
        if !attr.path().is_ident("prop") {
            continue;
        }
        attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("skip") {
                out.skip = true;
                return Ok(());
            }
            if meta.path.is_ident("display") {
                let value: Expr = meta.value()?.parse()?;
                if let Expr::Lit(expr_lit) = value
                    && let Lit::Str(s) = expr_lit.lit
                {
                    out.display = Some(s.value());
                    return Ok(());
                }
                return Err(meta.error("expected string literal for `display`"));
            }
            if meta.path.is_ident("min") {
                out.min = Some(parse_f64_expr(&meta.value()?.parse()?)?);
                return Ok(());
            }
            if meta.path.is_ident("max") {
                out.max = Some(parse_f64_expr(&meta.value()?.parse()?)?);
                return Ok(());
            }
            if meta.path.is_ident("step") {
                out.step = Some(parse_f64_expr(&meta.value()?.parse()?)?);
                return Ok(());
            }
            // Ignore unknown keys gracefully or reject? Reject unknown keys for clarity.
            if let Meta::Path(p) = Meta::Path(meta.path.clone()) {
                return Err(syn::Error::new_spanned(
                    p,
                    "unknown #[prop(...)] attribute; expected skip, display, min, max, or step",
                ));
            }
            Ok(())
        })?;
    }

    Ok(out)
}

fn parse_f64_expr(expr: &Expr) -> syn::Result<f64> {
    match expr {
        Expr::Lit(expr_lit) => match &expr_lit.lit {
            Lit::Float(f) => f.base10_parse::<f64>(),
            Lit::Int(i) => i.base10_parse::<i64>().map(|v| v as f64),
            _ => Err(syn::Error::new_spanned(expr, "expected numeric literal")),
        },
        Expr::Unary(unary) if matches!(unary.op, syn::UnOp::Neg(_)) => {
            Ok(-parse_f64_expr(&unary.expr)?)
        }
        _ => Err(syn::Error::new_spanned(expr, "expected numeric literal")),
    }
}

fn infer_property_kind(ty: &Type, attrs: &PropAttrs) -> proc_macro2::TokenStream {
    let Type::Path(tp) = ty else {
        return quote!(::replicant_script_sdk::PropertyKind::Dynamic);
    };
    let Some(seg) = tp.path.segments.last() else {
        return quote!(::replicant_script_sdk::PropertyKind::Dynamic);
    };
    let ident = seg.ident.to_string();
    let min_tok = match attrs.min {
        Some(v) => quote!(Some(#v)),
        None => quote!(None),
    };
    let max_tok = match attrs.max {
        Some(v) => quote!(Some(#v)),
        None => quote!(None),
    };
    let step_tok = match attrs.step {
        Some(v) => quote!(Some(#v)),
        None => quote!(None),
    };

    match ident.as_str() {
        "bool" => quote!(::replicant_script_sdk::PropertyKind::Bool),
        "i8" | "i16" | "i32" | "i64" | "isize" => quote!(::replicant_script_sdk::PropertyKind::I64 {
            min: #min_tok.map(|v: f64| v as i64),
            max: #max_tok.map(|v: f64| v as i64),
        }),
        "u8" | "u16" | "u32" | "u64" | "usize" => quote!(::replicant_script_sdk::PropertyKind::U64 {
            min: #min_tok.map(|v: f64| v.max(0.0) as u64),
            max: #max_tok.map(|v: f64| v.max(0.0) as u64),
        }),
        "f32" | "f64" => quote!(::replicant_script_sdk::PropertyKind::F64 {
            min: #min_tok,
            max: #max_tok,
            step: #step_tok,
        }),
        "String" => quote!(::replicant_script_sdk::PropertyKind::String),
        "Vec2" => quote!(::replicant_script_sdk::PropertyKind::Vec2),
        "Vec3" => quote!(::replicant_script_sdk::PropertyKind::Vec3),
        "Vec4" => quote!(::replicant_script_sdk::PropertyKind::Vec4),
        "Quat" => quote!(::replicant_script_sdk::PropertyKind::Quat),
        "ScriptEntity" => quote!(::replicant_script_sdk::PropertyKind::EntityRef),
        "Option" => {
            if let PathArguments::AngleBracketed(args) = &seg.arguments
                && let Some(GenericArgument::Type(inner)) = args.args.first()
            {
                let inner_kind = infer_property_kind(inner, attrs);
                return quote!(::replicant_script_sdk::PropertyKind::Option(Box::new(#inner_kind)));
            }
            quote!(::replicant_script_sdk::PropertyKind::Dynamic)
        }
        _ => quote!(::replicant_script_sdk::PropertyKind::Dynamic),
    }
}

fn expand_schema_impl(
    input: &DeriveInput,
    also_script_component: bool,
) -> syn::Result<proc_macro2::TokenStream> {
    let name = &input.ident;
    let (impl_generics, ty_generics, where_clause) = input.generics.split_for_impl();

    let Data::Struct(data_struct) = &input.data else {
        return Err(syn::Error::new_spanned(
            input,
            "ScriptProperties / ScriptComponent can only be derived for structs",
        ));
    };

    let mut field_descs = Vec::new();
    match &data_struct.fields {
        Fields::Named(named) => {
            for field in &named.named {
                let attrs = parse_prop_attrs(&field.attrs)?;
                if attrs.skip {
                    continue;
                }
                let field_name = field.ident.as_ref().unwrap().to_string();
                let display_name = attrs.display.clone().unwrap_or_else(|| field_name.clone());
                let kind = infer_property_kind(&field.ty, &attrs);
                field_descs.push(quote! {
                    ::replicant_script_sdk::PropertyFieldDesc {
                        name: #field_name.to_string(),
                        display_name: #display_name.to_string(),
                        kind: #kind,
                    }
                });
            }
        }
        Fields::Unnamed(unnamed) => {
            for (idx, field) in unnamed.unnamed.iter().enumerate() {
                let attrs = parse_prop_attrs(&field.attrs)?;
                if attrs.skip {
                    continue;
                }
                let field_name = idx.to_string();
                let display_name = attrs.display.clone().unwrap_or_else(|| field_name.clone());
                let kind = infer_property_kind(&field.ty, &attrs);
                field_descs.push(quote! {
                    ::replicant_script_sdk::PropertyFieldDesc {
                        name: #field_name.to_string(),
                        display_name: #display_name.to_string(),
                        kind: #kind,
                    }
                });
            }
        }
        Fields::Unit => {}
    }

    let component_impl = if also_script_component {
        let domain_tok = parse_script_domain_attr(&input.attrs)?;
        quote! {
            impl #impl_generics ::replicant_script_sdk::ScriptComponent for #name #ty_generics #where_clause {
                const DOMAIN: ::replicant_script_sdk::ScriptComponentDomain = #domain_tok;
            }
        }
    } else {
        quote! {}
    };

    Ok(quote! {
        impl #impl_generics ::replicant_script_sdk::HasPropertySchema for #name #ty_generics #where_clause {
            fn property_schema() -> ::replicant_script_sdk::PropertySchema {
                ::replicant_script_sdk::PropertySchema {
                    fields: vec![#(#field_descs),*],
                }
            }
        }
        #component_impl
    })
}
