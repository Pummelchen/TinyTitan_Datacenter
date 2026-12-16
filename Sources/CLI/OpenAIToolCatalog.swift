import Foundation
import Runtime

/// The model-facing tool definitions plus the names of custom (free-form)
/// tools. Qwen has one tool-call shape, so custom tools are exposed to it as a
/// function with one required string `input`; the protocol adapters convert the
/// call back to each API's custom-tool response shape.
struct OpenAIToolCatalog: Sendable {
    let modelTools: [SendableJSON]?
    let customNames: Set<String>
}

enum OpenAIToolCatalogBuilder {
    static func build(_ tools: [SendableJSON]?) throws -> OpenAIToolCatalog? {
        guard let tools else { return nil }
        var modelTools: [SendableJSON] = []
        var customNames: Set<String> = []
        for tool in tools {
            guard case .object(let object) = tool else {
                throw ToolChoiceError.invalidTool("entry is not an object")
            }
            guard case .string(let type)? = object["type"] else {
                throw ToolChoiceError.invalidTool("missing type")
            }
            switch type {
            case "function":
                if case .object(let function)? = object["function"],
                    case .string(let name)? = function["name"], !name.isEmpty
                {
                    modelTools.append(tool)
                    continue
                }
                guard case .string(let name)? = object["name"], !name.isEmpty else {
                    throw ToolChoiceError.invalidTool("function tool is missing a name")
                }
                var function = object
                function.removeValue(forKey: "type")
                modelTools.append(
                    .object([
                        "type": .string("function"),
                        "function": .object(function)
                    ]))
            case "custom":
                // Responses puts name/description/format at the top level;
                // Chat Completions nests them under `custom`.
                let custom: [String: SendableJSON]
                if case .object(let nested)? = object["custom"] {
                    custom = nested
                } else {
                    custom = object
                }
                guard case .string(let name)? = custom["name"], !name.isEmpty else {
                    throw ToolChoiceError.invalidTool("custom tool is missing a name")
                }
                customNames.insert(name)
                let function: [String: SendableJSON] = [
                    "name": .string(name),
                    "description": .string(customToolDescription(custom)),
                    "parameters": .object([
                        "type": .string("object"),
                        "properties": .object([
                            "input": .object([
                                "type": .string("string"),
                                "description": .string(
                                    "The complete raw text input for this custom tool.")
                            ])
                        ]),
                        "required": .array([.string("input")]),
                        "additionalProperties": .bool(false)
                    ]),
                    "strict": .bool(true)
                ]
                modelTools.append(
                    .object([
                        "type": .string("function"),
                        "function": .object(function)
                    ]))
            default:
                throw ToolChoiceError.invalidTool("tool type '\(type)' is not supported")
            }
        }
        return OpenAIToolCatalog(
            modelTools: modelTools.isEmpty ? nil : modelTools, customNames: customNames)
    }

    private static func customToolDescription(
        _ custom: [String: SendableJSON]
    ) -> String {
        var description = ""
        if case .string(let text)? = custom["description"] {
            description = text
        }
        if !description.isEmpty { description += "\n\n" }
        description +=
            "This is a free-form custom tool. Put its complete raw input in the string parameter `input`."
        if case .object(let format)? = custom["format"],
            case .string(let definition)? = format["definition"], !definition.isEmpty
        {
            description += "\n\nThe input must conform to this format:\n" + definition
        }
        return description
    }

    static func customInput(_ arguments: String) -> String {
        guard let parsed = SendableJSON.parse(arguments) else { return arguments }
        if case .object(let object) = parsed {
            if case .string(let input)? = object["input"] { return input }
            if object.count == 1, let value = object.values.first,
                case .string(let input) = value
            {
                return input
            }
            return arguments
        }
        if case .string(let input) = parsed { return input }
        if case .null = parsed { return "" }
        return arguments
    }
}
