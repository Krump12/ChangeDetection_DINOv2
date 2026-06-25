import React from "react";
import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { ProgressBar } from "../src/components/ProgressBar";

describe("ProgressBar", () => {
  it("renders idle state", () => {
    render(<ProgressBar job={null} />);
    expect(screen.getByText("未开始")).toBeTruthy();
  });
});
