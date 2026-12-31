import Foundation

func mistral5NanoParamsFixtureData() throws -> Data {
    guard let url = Bundle.module.url(
        forResource: "Mistral5NanoParams", withExtension: "json",
        subdirectory: "Fixtures")
    else {
        throw NSError(
            domain: "Mistral5NanoTestSupport", code: 1,
            userInfo: [NSLocalizedDescriptionKey: "missing Mistral5NanoParams.json fixture"])
    }
    return try Data(contentsOf: url)
}

func mistral5NanoNode1ManifestFixtureData() throws -> Data {
    guard let url = Bundle.module.url(
        forResource: "Mistral5NanoNode1Manifest", withExtension: "json",
        subdirectory: "Fixtures")
    else {
        throw NSError(
            domain: "Mistral5NanoTestSupport", code: 2,
            userInfo: [
                NSLocalizedDescriptionKey: "missing Mistral5NanoNode1Manifest.json fixture"
            ])
    }
    return try Data(contentsOf: url)
}
