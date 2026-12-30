# syntax=docker/dockerfile:1
FROM rust:1-slim-trixie AS build
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY src src
# The cache mounts keep compiled dependencies between builds.
RUN --mount=type=cache,target=/usr/local/cargo/registry --mount=type=cache,target=/src/target \
    cargo build --release --locked && cp target/release/kural /kural

# The exact model files, checked against their checksums. Having them in the
# image means a pod starts without the internet and can't get a changed model.
FROM scratch AS model
ARG FROM=https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f77366fa6b3b4b768ec3050bf629380bac
ADD --chmod=444 --checksum=sha256:5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c ${FROM}/model.safetensors /smollm2-135m/
ADD --chmod=444 --checksum=sha256:9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c ${FROM}/tokenizer.json /smollm2-135m/
ADD --chmod=444 --checksum=sha256:8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a ${FROM}/config.json /smollm2-135m/

# No shell or package manager, so there is little for an attacker to use.
FROM gcr.io/distroless/cc-debian13:nonroot
COPY --from=model /smollm2-135m /models/smollm2-135m
COPY --from=build /kural /kural
ENV KURAL_MODEL=/models/smollm2-135m KURAL_LISTEN=0.0.0.0:8080
EXPOSE 8080
ENTRYPOINT ["/kural"]
CMD ["serve"]
