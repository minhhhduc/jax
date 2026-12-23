use jax::experimental::jax2tf::tests::{flax_models, has_test_module};
use jax::_src::core::SourceErrorClass;

#[test]
fn the_flax_model_directory_is_mapped_as_one_contract_module() {
    assert!(has_test_module("flax_models"));
    for name in flax_models::MODEL_FILES {
        assert!(flax_models::has_model_file(name));
    }
    assert_eq!(flax_models::actor_critic::ActorCritic::new(4).unwrap().output_widths(), (4, 1));
    assert!(flax_models::actor_critic::ActorCritic::new(0).unwrap_err().source_class() == Some(SourceErrorClass::ValueError));
}

#[test]
fn sequence_and_graph_contracts_validate_shapes_and_defaults() {
    let mask = flax_models::bilstm_classifier::sequence_mask_contract(&[1, 2], 3).unwrap();
    assert_eq!((mask.batch_size, mask.max_length), (2, 3));
    assert!(flax_models::bilstm_classifier::sequence_mask_contract(&[4], 3).is_err());
    assert_eq!(flax_models::bilstm_classifier::flip_sequences_contract(&[2, 3], &[1, 2]).unwrap(), [2, 3]);
    assert!(flax_models::gnn::validate_graph_config(8, 2, 3, 4).is_ok());
    assert!(flax_models::gnn::validate_graph_config(0, 2, 3, 4).is_err());
}

#[test]
fn image_sequence_and_vae_descriptors_preserve_source_contracts() {
    assert_eq!(flax_models::cnn::contract().output_classes, 10);
    assert_eq!(flax_models::resnet::variant("ResNet50").unwrap().stage_sizes, &[3, 4, 6, 3]);
    assert!(flax_models::resnet::variant("missing").is_none());
    assert_eq!(flax_models::seq2seq_lstm::Seq2seqConfig::new(false, 128, 32).validate().unwrap().eos_id, 1);
    assert_eq!(flax_models::vae::Vae::default().latents, 20);
    assert_eq!(flax_models::vae::reparameterize_contract(20).unwrap(), (20, 20));
}

#[test]
fn transformer_defaults_and_shape_guards_match_flax_signatures() {
    let lm = flax_models::transformer_lm1b::TransformerConfig::new(1000, 1000).unwrap();
    assert_eq!((lm.emb_dim, lm.num_heads, lm.num_layers, lm.mlp_dim), (512, 8, 6, 2048));
    assert!(flax_models::transformer_lm1b::shift_right_contract(2, 1).is_ok());
    assert!(flax_models::transformer_nlp_seq::validate_input_rank(3).is_err());
    let wmt = flax_models::transformer_wmt::TransformerConfig::new(1000, 1000).unwrap();
    assert_eq!(wmt.dropout_rate, 0.1);
    assert!(flax_models::transformer_wmt::validate_encoder_decoder_ranks(2, 2).is_ok());
}
