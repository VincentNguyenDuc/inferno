#include <inferno/inferno.hpp>

#include <print>

using namespace inferno;

int main() {
    // 1. The model
    NeuralNetwork net(
        Attention<2, 8>(), Linear<8, 16>(activations::relu), Linear<16, 1>(activations::identity)
    );

    // 2. The data: one row per token. Token A = [1, 0], token B = [0, 1].
    //    Target for each token: 1 if there has been a B so far, else 0.
    const Dataset<2, 1> dataset = {
        {Tensor<3, 2>{1, 0, 1, 0, 1, 0}, Tensor<3, 1>{0, 0, 0}}, // A A A
        {Tensor<3, 2>{1, 0, 0, 1, 1, 0}, Tensor<3, 1>{0, 1, 1}}, // A B A
        {Tensor<3, 2>{0, 1, 1, 0, 1, 0}, Tensor<3, 1>{1, 1, 1}}, // B A A
        {Tensor<2, 2>{1, 0, 0, 1}, Tensor<2, 1>{0, 1}},          // A B
    };

    // 3. Training
    optimizers::Adam adam(0.01f);
    Trainer trainer(net, losses::mse, adam);
    trainer.train(dataset, 200);

    // 4. Using it, on a sequence it has not seen: A A B A
    const auto prediction = net.forward(Tensor<4, 2>{1, 0, 1, 0, 0, 1, 1, 0});
    std::println("{}", prediction.values());
}
