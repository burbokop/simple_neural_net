use simple_neural_net::{compose_layers, Layer, PerceptronLayer};

const INPUT: usize = 3;
const HIDDEN: usize = 2;

/// Layer sizes may be constants and const expressions, not only literals.
#[test]
fn constants_and_expressions_as_sizes() {
    compose_layers!(Net, INPUT, HIDDEN * 2, 1);

    let l0: PerceptronLayer<f64, INPUT, { HIDDEN * 2 }> = [
        ([1., 0., 0.], 0.).into(),
        ([0., 1., 0.], 0.).into(),
        ([0., 0., 1.], 0.).into(),
        ([1., 1., 1.], 0.).into(),
    ]
    .into();
    let l1: PerceptronLayer<f64, 4, 1> = [([1., 1., 1., 1.], 0.5).into()].into();
    let net = Net::new(l0, l1);

    let out = net.proceed(&[1., 2., 3.], |x| x);
    assert_eq!(out[0], 1. + 2. + 3. + 6. - 0.5);
    let (hidden, out) = net.proceed_verbosely(&[1., 2., 3.], |x| x);
    assert_eq!(*hidden, [1., 2., 3., 6.]);
    assert_eq!(out[0], 11.5);
}
